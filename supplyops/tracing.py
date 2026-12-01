"""Lightweight tracing: nested spans and events written as JSON lines, one file per run.

Each LLM span records model, tokens, cost and latency; each tool span records arguments,
result size and errors. `summarize` turns a trace into the numbers you watch in production:
calls per model, p50/p95 latency, cost, tool error rate and how often extraction fell back.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np


class Span:
    def __init__(self, tracer: "Tracer", name: str, parent: str | None, attrs: dict):
        self.tracer, self.name, self.parent = tracer, name, parent
        self.id = uuid.uuid4().hex[:12]
        self.attrs = dict(attrs)
        self.start = time.time()

    def set(self, **attrs: Any) -> None:
        self.attrs.update(attrs)

    def record_llm(self, r) -> None:
        self.set(model=r.model, input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                 cost_usd=round(r.cost_usd, 6), llm_latency_s=round(r.latency_s, 4),
                 tool_calls=[c.name for c in r.tool_calls])


class Tracer:
    def __init__(self, path: Path | None, run_id: str | None = None):
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.path = path
        self.records: list[dict] = []
        self._stack: list[str] = []
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)

    @classmethod
    def null(cls) -> "Tracer":
        return cls(None)

    @classmethod
    def for_run(cls, runs_dir: str | Path = "runs") -> "Tracer":
        t = cls(None)
        t.path = Path(runs_dir) / t.run_id / "trace.jsonl"
        t.path.parent.mkdir(parents=True, exist_ok=True)
        return t

    def _write(self, rec: dict) -> None:
        rec["run_id"] = self.run_id
        self.records.append(rec)
        if self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        sp = Span(self, name, self._stack[-1] if self._stack else None, attrs)
        self._stack.append(sp.id)
        status, err = "ok", None
        try:
            yield sp
        except Exception as e:  # recorded, then re-raised
            status, err = "error", f"{type(e).__name__}: {e}"
            raise
        finally:
            self._stack.pop()
            self._write({"type": "span", "name": name, "id": sp.id, "parent": sp.parent,
                         "start": sp.start, "duration_s": round(time.time() - sp.start, 4),
                         "status": status, "error": err, **sp.attrs})

    def event(self, name: str, **attrs: Any) -> None:
        self._write({"type": "event", "name": name, "parent": self._stack[-1] if self._stack else None,
                     "time": time.time(), **attrs})


def summarize(records: list[dict]) -> dict:
    llm = [r for r in records if r.get("type") == "span" and r["name"].startswith("llm.")]
    tools = [r for r in records if r.get("type") == "span" and r["name"].startswith("tool.")]
    lat = [r["duration_s"] for r in llm]
    by_model: dict[str, dict] = {}
    for r in llm:
        m = by_model.setdefault(r.get("model", "?"), {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
        m["calls"] += 1
        m["input_tokens"] += r.get("input_tokens", 0)
        m["output_tokens"] += r.get("output_tokens", 0)
        m["cost_usd"] = round(m["cost_usd"] + r.get("cost_usd", 0.0), 6)
    events = [r["name"] for r in records if r.get("type") == "event"]
    return {
        "llm_calls": len(llm),
        "llm_latency_p50_s": round(float(np.percentile(lat, 50)), 4) if lat else 0.0,
        "llm_latency_p95_s": round(float(np.percentile(lat, 95)), 4) if lat else 0.0,
        "by_model": by_model,
        "tool_calls": len(tools),
        "tool_errors": sum(r["status"] == "error" or bool(r.get("tool_error")) for r in tools),
        "extract_invalid_outputs": events.count("extract.invalid_output"),
        "extract_fallbacks": events.count("extract.fallback_to_rules"),
        "guardrail_blocks": events.count("guardrail.blocked"),
    }


def load(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
