"""One small interface over several LLM back ends.

  openai:<model>       OpenAI
  openrouter:<model>   OpenRouter (any model it serves, e.g. deepseek/deepseek-chat, moonshotai/kimi-k2)
  vllm:<model>         a self-hosted OpenAI-compatible server (vLLM, Ollama, llama.cpp); set SUPPLYOPS_VLLM_URL
  anthropic:<model>    Anthropic
  hf:<repo id>         a local Hugging Face model through transformers (JSON extraction only, no tool calls)
  scripted             deterministic offline policy so the project runs and tests without any API key

Every back end returns the same LLMResponse, so the agent, the evals and the tracer never care
which provider served a call. Prices are read from models.json so cost tracking is not hard-coded.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

PRICES_FILE = Path(__file__).resolve().parent.parent / "models.json"


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0

    @property
    def cost_usd(self) -> float:
        p = load_prices().get(self.model)
        if not p:
            return 0.0
        return (self.input_tokens * p["input_per_mtok"] + self.output_tokens * p["output_per_mtok"]) / 1e6


def load_prices() -> dict:
    try:
        return json.loads(PRICES_FILE.read_text())["models"]
    except (OSError, KeyError, json.JSONDecodeError):
        return {}


class LLM(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False, task: str = "agent") -> LLMResponse: ...


class OpenAICompatible:
    """OpenAI chat completions, and anything that speaks the same protocol."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, label: str = "openai"):
        from openai import OpenAI  # optional dependency
        self.name = f"{label}:{model}"
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "none"))

    def chat(self, messages, tools=None, json_mode=False, task="agent"):
        # our internal tool messages carry a "name" key for tracing; the API does not need it
        clean = [{k: v for k, v in m.items() if not (m["role"] == "tool" and k == "name")} for m in messages]
        kwargs: dict[str, Any] = {"model": self.model, "messages": clean, "temperature": 0}
        if tools:
            kwargs["tools"] = [{"type": "function", "function": t} for t in tools]
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        r = self.client.chat.completions.create(**kwargs)
        msg = r.choices[0].message
        calls = [ToolCall(c.id, c.function.name, json.loads(c.function.arguments or "{}"))
                 for c in (msg.tool_calls or [])]
        u = r.usage
        return LLMResponse(msg.content, calls, self.name, getattr(u, "prompt_tokens", 0),
                           getattr(u, "completion_tokens", 0), time.perf_counter() - t0)


class AnthropicLLM:
    def __init__(self, model: str):
        import anthropic  # optional dependency
        self.name = f"anthropic:{model}"
        self.model = model
        self.client = anthropic.Anthropic()

    @staticmethod
    def _convert(messages: list[dict]) -> tuple[str, list[dict]]:
        system, out = "", []
        for m in messages:
            if m["role"] == "system":
                system += m["content"] + "\n"
            elif m["role"] == "tool":
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]})
            elif m["role"] == "assistant" and m.get("tool_calls"):
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["function"]["name"],
                            "input": json.loads(c["function"]["arguments"])} for c in m["tool_calls"]]
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        merged: list[dict] = []  # Anthropic wants alternating roles; merge consecutive tool results
        for m in out:
            if merged and merged[-1]["role"] == m["role"] == "user" and isinstance(m["content"], list) \
                    and isinstance(merged[-1]["content"], list):
                merged[-1]["content"].extend(m["content"])
            else:
                merged.append(m)
        return system.strip(), merged

    def chat(self, messages, tools=None, json_mode=False, task="agent"):
        system, msgs = self._convert(messages)
        if json_mode:
            system += "\nRespond with a single JSON object and nothing else."
        kwargs: dict[str, Any] = {"model": self.model, "max_tokens": 2048, "system": system,
                                  "messages": msgs, "temperature": 0}
        if tools:
            kwargs["tools"] = [{"name": t["name"], "description": t["description"],
                                "input_schema": t["parameters"]} for t in tools]
        t0 = time.perf_counter()
        r = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in r.content if b.type == "text") or None
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in r.content if b.type == "tool_use"]
        return LLMResponse(text, calls, self.name, r.usage.input_tokens, r.usage.output_tokens,
                           time.perf_counter() - t0)


class HFLocal:
    """Small local model through transformers. Used for extraction, where a 1-3B instruct model
    can be good enough and costs nothing per call."""

    def __init__(self, repo_id: str):
        from transformers import pipeline  # optional dependency
        self.name = f"hf:{repo_id}"
        self.pipe = pipeline("text-generation", model=repo_id, device_map="auto")

    def chat(self, messages, tools=None, json_mode=False, task="agent"):
        if tools:
            raise NotImplementedError("hf back end is used for extraction only")
        t0 = time.perf_counter()
        out = self.pipe(messages, max_new_tokens=400, do_sample=False)
        text = out[0]["generated_text"][-1]["content"]
        tok = self.pipe.tokenizer
        n_in = len(tok.apply_chat_template(messages, tokenize=True))
        return LLMResponse(text, [], self.name, n_in, len(tok.encode(text)), time.perf_counter() - t0)


class ScriptedLLM:
    """Offline stand-in. For extraction it runs the rules baseline; as an agent it follows the
    standard operating procedure a planner would: look at the network, read supplier mail,
    re-plan, simulate, then submit. It exercises the exact same tool loop as a real model."""

    name = "scripted"

    def chat(self, messages, tools=None, json_mode=False, task="agent"):
        if task == "extract":
            from .extract import rules_extract
            email = messages[-1]["content"].split("EMAIL:", 1)[-1]
            return LLMResponse(rules_extract(email).model_dump_json(), model=self.name)
        done = [m.get("name") for m in messages if m["role"] == "tool"]
        inbox = json.loads(next((m["content"] for m in messages if m["role"] == "tool"
                                 and m.get("name") == "get_network_state"), "{}")).get("unread_supplier_emails", [])

        def call(name: str, **args) -> LLMResponse:
            return LLMResponse(None, [ToolCall(f"call_{uuid.uuid4().hex[:8]}", name, args)], model=self.name)

        if "get_network_state" not in done:
            return call("get_network_state")
        read = done.count("apply_supplier_update")
        if read < len(inbox):
            return call("apply_supplier_update", email_id=inbox[read]["id"])
        if "run_optimizer" not in done:
            return call("run_optimizer", horizon_days=28, service_level=0.95)
        plan_id = json.loads([m for m in messages if m.get("name") == "run_optimizer"][-1]["content"])["plan_id"]
        if "simulate_plan" not in done:
            return call("simulate_plan", plan_id=plan_id, scenarios=20)
        if "submit_orders" not in done:
            return call("submit_orders", plan_id=plan_id)
        result = json.loads([m for m in messages if m.get("name") == "submit_orders"][-1]["content"])
        sim = json.loads([m for m in messages if m.get("name") == "simulate_plan"][-1]["content"])
        return LLMResponse(
            f"Read {read} supplier emails and re-planned. Plan {plan_id}: {result.get('lines', 0)} order lines, "
            f"status {result.get('status')}. Simulated fill rate {sim['plan']['fill_rate']:.1%} vs "
            f"{sim['baseline_min_max']['fill_rate']:.1%} for the min-max baseline.", model=self.name)


def get_llm(spec: str) -> LLM:
    if spec == "scripted":
        return ScriptedLLM()
    provider, _, model = spec.partition(":")
    if provider == "openai":
        return OpenAICompatible(model)
    if provider == "openrouter":
        return OpenAICompatible(model, "https://openrouter.ai/api/v1", os.environ.get("OPENROUTER_API_KEY"), "openrouter")
    if provider == "vllm":
        return OpenAICompatible(model, os.environ.get("SUPPLYOPS_VLLM_URL", "http://localhost:8000/v1"),
                                os.environ.get("SUPPLYOPS_VLLM_KEY", "none"), "vllm")
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "hf":
        return HFLocal(model)
    raise ValueError(f"unknown model spec {spec!r}")
