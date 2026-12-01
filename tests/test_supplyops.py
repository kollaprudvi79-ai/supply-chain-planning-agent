import json

import numpy as np
import pytest

from supplyops.agent import AgentState, PlanningAgent, apply_update
from supplyops.evals import eval_extraction, select_model
from supplyops.extract import llm_extract, rules_extract
from supplyops.forecast import forecast
from supplyops.llm import AnthropicLLM, LLMResponse, ScriptedLLM, ToolCall
from supplyops.optimizer import optimize
from supplyops.scenario import demo
from supplyops.schemas import OrderLine, SupplierUpdate, UpdateType
from supplyops.simulate import min_max_baseline, sample_demand, simulate, validate
from supplyops.tracing import Tracer, summarize
from supplyops.world import make_world


@pytest.fixture
def world():
    return make_world(7)


class FakeLLM:
    """Replays canned responses so we can test failure paths without a provider."""

    name = "fake"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, json_mode=False, task="agent"):
        self.calls.append(messages)
        return self.responses.pop(0)


# ---- forecasting and optimisation ---------------------------------------------------------

def test_forecast_beats_flat_mean_on_seasonal_series():
    t = np.arange(140)
    y = 100 + 40 * np.sin(2 * np.pi * t / 7)
    fc = forecast(y, 14)
    assert fc.method in {"seasonal_naive", "holt_dow"}
    assert fc.wape < 0.05


def test_plan_is_valid_and_respects_capacity(world):
    plan = optimize(world, 28, 0.95)
    assert plan.lines
    assert [i for i in validate(world, plan) if i.severity == "error"] == []
    for line in plan.lines:
        assert line.quantity % world.skus[line.sku].case_size == 0


def test_capacity_cut_moves_volume_off_the_factory(world):
    before = sum(l.quantity for l in optimize(world, 28, 0.95).lines if l.source == "FAC-B")
    cut = world.copy()
    cut.factories["FAC-B"].capacity_factor, cut.factories["FAC-B"].capacity_factor_weeks = 0.2, 4
    after = sum(l.quantity for l in optimize(cut, 28, 0.95).lines if l.source == "FAC-B")
    assert after < before


def test_plan_beats_baselines_in_simulation(world):
    plan, base = optimize(world, 28, 0.95), min_max_baseline(world, 28)
    res = {"plan": [], "base": [], "none": []}
    for i in range(10):
        d = sample_demand(world, 28, np.random.default_rng(i))
        res["plan"].append(simulate(world, plan, d, 28))
        res["base"].append(simulate(world, base, d, 28))
        res["none"].append(simulate(world, None, d, 28))
    mean = {k: np.mean([r.total_cost for r in v]) for k, v in res.items()}
    fill = {k: np.mean([r.fill_rate for r in v]) for k, v in res.items()}
    assert mean["plan"] < mean["base"] < mean["none"]
    assert fill["plan"] > fill["base"]


def test_guardrails_catch_bad_orders(world):
    plan = optimize(world, 28, 0.95)
    plan.lines.append(OrderLine(kind="PO", sku="BAR-CHOC-12", source="FAC-A", destination="WH-NJ",
                                quantity=1_000_001, unit_cost=1, freight_per_unit=0, arrival_day=5))
    msgs = [i.message for i in validate(world, plan) if i.severity == "error"]
    assert any("case size" in m for m in msgs)
    assert any("over capacity" in m for m in msgs)


# ---- extraction ----------------------------------------------------------------------------

def test_rules_baseline_on_golden_set():
    r = eval_extraction(None)
    assert r["emails"] == 24
    assert r["field_accuracy"] > 0.9


def test_rules_convert_cases_to_units():
    u = rules_extract("Confirming PO 7710, 10 cases of SHAKE-VAN-4.")
    assert u.quantity == 120 and u.po_number == "PO-7710"


def test_llm_extract_repairs_invalid_json():
    good = SupplierUpdate(update_type=UpdateType.DELAY, po_number="PO-1", delay_days=3).model_dump_json()
    llm = FakeLLM([LLMResponse("not json at all"), LLMResponse(good)])
    tracer = Tracer.null()
    u = llm_extract(llm, "PO 1 is 3 days late", tracer)
    assert u.delay_days == 3 and not u.needs_human_review
    assert "Error" in llm.calls[1][-1]["content"]  # the error was fed back to the model
    assert summarize(tracer.records)["extract_invalid_outputs"] == 1


def test_llm_extract_falls_back_and_flags_review():
    llm = FakeLLM([LLMResponse("{}"), LLMResponse('{"update_type": "teleport"}')])
    tracer = Tracer.null()
    u = llm_extract(llm, "PO 9 delayed by 2 days", tracer)
    assert u.needs_human_review and u.delay_days == 2
    assert summarize(tracer.records)["extract_fallbacks"] == 1


def test_hallucinated_po_goes_to_review():
    out = SupplierUpdate(update_type=UpdateType.CANCELLATION, po_number="PO-9999").model_dump_json()
    u = llm_extract(FakeLLM([LLMResponse(out)]), "cancel it", known_pos={"PO-1041"})
    assert u.needs_human_review


def test_select_model_prefers_cheapest_that_clears_bar():
    board = [{"model": "rules", "exact_match": 0.8, "cost_usd": 0, "llm_latency_p95_s": 0},
             {"model": "scripted", "exact_match": 0.9, "cost_usd": 0, "llm_latency_p95_s": 0}]
    assert select_model(board, 0.85)["model"] == "scripted"
    assert select_model(board, 0.95) is None


# ---- agent -----------------------------------------------------------------------------------

def test_apply_update_changes_world(world):
    po = next(iter(world.warehouses["WH-NJ"].inbound + world.warehouses["WH-TX"].inbound))["po"]
    before = world.find_inbound(po)[1]["arrival_day"]
    apply_update(world, SupplierUpdate(update_type=UpdateType.DELAY, po_number=po, delay_days=6))
    assert world.find_inbound(po)[1]["arrival_day"] == before + 6
    msg = apply_update(world, SupplierUpdate(update_type=UpdateType.CAPACITY_CHANGE, supplier="FAC-B",
                                             capacity_pct_change=-40, effective_weeks=3))
    assert world.factories["FAC-B"].capacity_factor == pytest.approx(0.6) and "FAC-B" in msg


def test_scripted_agent_end_to_end(tmp_path):
    w, inbox = demo(7)
    state = AgentState(world=w, inbox=inbox, outbox_dir=tmp_path)
    tracer = Tracer(tmp_path / "trace.jsonl")
    text = PlanningAgent(ScriptedLLM(), state, tracer).run()
    assert state.submitted and "fill rate" in text
    assert len(state.applied) == 4 and len(state.review_queue) == 1
    assert (tmp_path / f"{state.submitted[0]}.json").exists()
    s = summarize(tracer.records)
    assert s["tool_errors"] == 0 and s["tool_calls"] == 9


def test_tool_errors_go_back_to_the_model(tmp_path):
    w, inbox = demo(7)
    llm = FakeLLM([
        LLMResponse(None, [ToolCall("c1", "simulate_plan", {"plan_id": "nope"})]),
        LLMResponse(None, [ToolCall("c2", "launch_rockets", {})]),
        LLMResponse("I could not find that plan, stopping."),
    ])
    tracer = Tracer.null()
    out = PlanningAgent(llm, AgentState(world=w, inbox=inbox, outbox_dir=tmp_path), tracer).run()
    assert out.startswith("I could not")
    tool_msgs = [m for m in llm.calls[-1] if m["role"] == "tool"]
    assert all("error" in json.loads(m["content"]) for m in tool_msgs)
    assert summarize(tracer.records)["tool_errors"] == 2


def test_budget_sends_plan_to_approval(tmp_path):
    w, inbox = demo(7)
    state = AgentState(world=w, inbox=inbox, outbox_dir=tmp_path, approval_budget=1.0)
    PlanningAgent(ScriptedLLM(), state).run()
    saved = json.loads((tmp_path / f"{state.submitted[0]}.json").read_text())
    assert saved["status"] == "pending_approval"


def test_step_limit():
    w, inbox = demo(7)
    loop = [LLMResponse(None, [ToolCall(f"c{i}", "get_network_state", {})]) for i in range(5)]
    out = PlanningAgent(FakeLLM(loop), AgentState(world=w, inbox=inbox, outbox_dir=None), max_steps=3).run()
    assert out.startswith("Stopped")


# ---- providers ---------------------------------------------------------------------------------

def test_anthropic_message_conversion():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "t1", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "t2", "arguments": '{"x": 1}'}}]},
        {"role": "tool", "tool_call_id": "a", "name": "t1", "content": "1"},
        {"role": "tool", "tool_call_id": "b", "name": "t2", "content": "2"},
    ]
    system, out = AnthropicLLM._convert(msgs)
    assert system == "sys"
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert [b["tool_use_id"] for b in out[2]["content"]] == ["a", "b"]
    assert out[1]["content"][1]["input"] == {"x": 1}
