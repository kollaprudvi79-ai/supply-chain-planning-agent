"""The planning agent: an LLM in a tool-calling loop over the network, the optimizer and the simulator.

The model decides what to look at and in what order; the numbers always come from code. The
LLM reads supplier mail and decides how to react, the LP does the arithmetic, the simulator
checks the plan against random demand, and guardrails decide whether orders can be
submitted or must wait for a human.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .extract import llm_extract
from .llm import LLM
from .optimizer import optimize
from .schemas import Plan, SupplierUpdate, UpdateType
from .simulate import min_max_baseline, sample_demand, simulate, validate
from .tracing import Tracer
from .world import World

SYSTEM = """You are a supply chain planner for a consumer-goods brand with two co-manufacturers and three
warehouses. Your job each morning: review the network, process every unread supplier email so the
plan reflects reality, produce a replenishment and transfer plan, check it in simulation, and
submit it. Use the tools; never invent quantities or costs yourself. If simulation shows a fill
rate below 90%, re-run the optimizer with a higher service level before submitting. Finish with a
short summary for the operations lead: what changed, what you ordered, and any risks."""

TOOLS = [
    {"name": "get_network_state", "description": "On-hand stock, inbound purchase orders, factory capacity and unread supplier emails.",
     "parameters": {"type": "object", "properties": {}, "required": []}},
    {"name": "apply_supplier_update", "description": "Read one supplier email, extract the change and apply it to the network model. Ambiguous emails are queued for a human instead.",
     "parameters": {"type": "object", "properties": {"email_id": {"type": "string"}}, "required": ["email_id"]}},
    {"name": "forecast_demand", "description": "Demand forecast for one SKU at one warehouse, with the method chosen by backtest and its error.",
     "parameters": {"type": "object", "properties": {"sku": {"type": "string"}, "warehouse": {"type": "string"},
                                                     "horizon_days": {"type": "integer", "minimum": 7, "maximum": 90}},
                    "required": ["sku", "warehouse"]}},
    {"name": "run_optimizer", "description": "Build a minimum-cost production and transfer plan that covers forecast demand plus safety stock within capacity.",
     "parameters": {"type": "object", "properties": {"horizon_days": {"type": "integer", "minimum": 14, "maximum": 56},
                                                     "service_level": {"type": "number", "minimum": 0.5, "maximum": 0.995}},
                    "required": ["horizon_days", "service_level"]}},
    {"name": "simulate_plan", "description": "Monte Carlo check of a plan against random demand, compared with doing nothing and with a min-max reorder baseline.",
     "parameters": {"type": "object", "properties": {"plan_id": {"type": "string"}, "scenarios": {"type": "integer", "minimum": 5, "maximum": 200}},
                    "required": ["plan_id"]}},
    {"name": "submit_orders", "description": "Validate a plan and write its POs and transfer orders to the outbox. Plans over the approval budget wait for a human.",
     "parameters": {"type": "object", "properties": {"plan_id": {"type": "string"}}, "required": ["plan_id"]}},
]


@dataclass
class AgentState:
    world: World
    inbox: list[dict]
    outbox_dir: Path
    approval_budget: float = 250_000.0
    plans: dict[str, Plan] = field(default_factory=dict)
    applied: list[dict] = field(default_factory=list)
    review_queue: list[dict] = field(default_factory=list)
    submitted: list[str] = field(default_factory=list)


def apply_update(world: World, u: SupplierUpdate) -> str:
    """Mutate the network model to reflect one supplier update. Returns what changed."""
    if u.needs_human_review:
        return "queued for human review"
    if u.update_type in (UpdateType.DELAY, UpdateType.CANCELLATION) and u.po_number:
        hit = world.find_inbound(u.po_number)
        if not hit:
            return f"{u.po_number} not found in inbound, nothing changed"
        wh, item = hit
        if u.update_type == UpdateType.CANCELLATION:
            wh.inbound.remove(item)
            return f"removed {u.po_number} ({item['qty']} {item['sku']}) from {wh.id} inbound"
        days = u.delay_days or 0
        if not days and u.new_date:
            days = max((u.new_date - _today()).days - item["arrival_day"], 0)
        item["arrival_day"] += days
        return f"{u.po_number} now arrives day {item['arrival_day']} at {wh.id} (+{days})"
    if u.update_type == UpdateType.CAPACITY_CHANGE and u.supplier in world.factories and u.capacity_pct_change:
        f = world.factories[u.supplier]
        f.capacity_factor = max(0.0, 1 + u.capacity_pct_change / 100)
        f.capacity_factor_weeks = u.effective_weeks or 4
        return f"{f.id} capacity x{f.capacity_factor:.2f} for {f.capacity_factor_weeks} weeks"
    if u.update_type == UpdateType.PRICE_CHANGE and u.supplier in world.factories and u.price_pct_change:
        f = world.factories[u.supplier]
        skus = [u.sku] if u.sku else list(f.unit_cost)
        for s in skus:
            f.unit_cost[s] = round(f.unit_cost[s] * (1 + u.price_pct_change / 100), 4)
        return f"{f.id} unit cost {u.price_pct_change:+.1f}% on {len(skus)} SKU(s)"
    if u.update_type == UpdateType.CONFIRMATION:
        return "confirmation, no change"
    return "no actionable change"


def _today():
    from datetime import date
    return date(2026, 12, 1)


class PlanningAgent:
    def __init__(self, llm: LLM, state: AgentState, tracer: Tracer | None = None,
                 extractor_llm: LLM | None = None, max_steps: int = 20):
        self.llm, self.state, self.tracer = llm, state, tracer or Tracer.null()
        self.extractor = extractor_llm or llm
        self.max_steps = max_steps
        self.handlers: dict[str, Callable[..., Any]] = {
            "get_network_state": self._network_state, "apply_supplier_update": self._apply_update,
            "forecast_demand": self._forecast, "run_optimizer": self._optimize,
            "simulate_plan": self._simulate, "submit_orders": self._submit,
        }

    # ---- tools -------------------------------------------------------------------------
    def _network_state(self) -> dict:
        w = self.state.world
        return {
            "warehouses": {wid: {"on_hand": wh.on_hand, "inbound": wh.inbound} for wid, wh in w.warehouses.items()},
            "factories": {f.id: {"name": f.name, "lead_time_days": f.lead_time_days,
                                 "capacity_factor": f.capacity_factor} for f in w.factories.values()},
            "unread_supplier_emails": [{"id": e["id"], "from": e["from"], "subject": e["subject"]}
                                       for e in self.state.inbox if not e.get("read")],
        }

    def _apply_update(self, email_id: str) -> dict:
        email = next((e for e in self.state.inbox if e["id"] == email_id), None)
        if email is None:
            raise KeyError(f"no email {email_id}")
        known = {i["po"] for wh in self.state.world.warehouses.values() for i in wh.inbound}
        u = llm_extract(self.extractor, f"From: {email['from']}\nSubject: {email['subject']}\n\n{email['body']}",
                        self.tracer, known)
        change = apply_update(self.state.world, u)
        email["read"] = True
        rec = {"email_id": email_id, "update": json.loads(u.model_dump_json()), "change": change}
        (self.state.review_queue if u.needs_human_review else self.state.applied).append(rec)
        return rec

    def _forecast(self, sku: str, warehouse: str, horizon_days: int = 28) -> dict:
        from .forecast import forecast
        fc = forecast(self.state.world.demand_history[(sku, warehouse)], horizon_days)
        return {"method": fc.method, "total_units": round(fc.total), "daily_mean": round(fc.total / horizon_days, 1),
                "backtest_wape": round(fc.wape, 3)}

    def _optimize(self, horizon_days: int = 28, service_level: float = 0.95) -> dict:
        plan = optimize(self.state.world, horizon_days, service_level)
        self.state.plans[plan.plan_id] = plan
        return {"plan_id": plan.plan_id, "lines": len(plan.lines), "total_cost": plan.total_cost,
                "expected_shortfall_units": plan.expected_shortfall_units, "notes": plan.notes}

    def _simulate(self, plan_id: str, scenarios: int = 20) -> dict:
        plan = self.state.plans[plan_id]
        base = min_max_baseline(self.state.world, plan.horizon_days)
        out: dict[str, list] = {"plan": [], "baseline_min_max": [], "do_nothing": []}
        for i in range(scenarios):
            d = sample_demand(self.state.world, plan.horizon_days, np.random.default_rng(1000 + i))
            out["plan"].append(simulate(self.state.world, plan, d, plan.horizon_days))
            out["baseline_min_max"].append(simulate(self.state.world, base, d, plan.horizon_days))
            out["do_nothing"].append(simulate(self.state.world, None, d, plan.horizon_days))
        return {k: {"fill_rate": round(float(np.mean([r.fill_rate for r in v])), 4),
                    "total_cost": round(float(np.mean([r.total_cost for r in v])), 2)} for k, v in out.items()}

    def _submit(self, plan_id: str) -> dict:
        plan = self.state.plans[plan_id]
        issues = validate(self.state.world, plan, self.state.approval_budget)
        errors = [i for i in issues if i.severity == "error"]
        if errors:
            self.tracer.event("guardrail.blocked", plan_id=plan_id, errors=[e.message for e in errors])
            return {"status": "blocked", "errors": [e.message for e in errors]}
        status = "pending_approval" if plan.total_cost > self.state.approval_budget else "submitted"
        self.state.outbox_dir.mkdir(parents=True, exist_ok=True)
        (self.state.outbox_dir / f"{plan_id}.json").write_text(json.dumps({
            "status": status, "plan": json.loads(plan.model_dump_json()),
            "warnings": [i.message for i in issues], "created": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=2))
        self.state.submitted.append(plan_id)
        return {"status": status, "lines": len(plan.lines), "total_cost": plan.total_cost,
                "warnings": [i.message for i in issues]}

    # ---- loop --------------------------------------------------------------------------
    def run(self, task: str = "Run the daily planning cycle.") -> str:
        messages: list[dict] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
        with self.tracer.span("agent.run", model=self.llm.name) as run_span:
            for step in range(self.max_steps):
                with self.tracer.span("llm.agent_step", step=step) as sp:
                    r = self.llm.chat(messages, tools=TOOLS)
                    sp.record_llm(r)
                if not r.tool_calls:
                    run_span.set(steps=step + 1, outcome="final")
                    return r.content or ""
                messages.append({"role": "assistant", "content": r.content, "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in r.tool_calls]})
                for c in r.tool_calls:
                    messages.append({"role": "tool", "tool_call_id": c.id, "name": c.name,
                                     "content": self._call_tool(c.name, c.arguments)})
            run_span.set(steps=self.max_steps, outcome="max_steps")
        return "Stopped: step limit reached before the plan was finished."

    def _call_tool(self, name: str, args: dict) -> str:
        with self.tracer.span(f"tool.{name}", arguments=args) as sp:
            if name not in self.handlers:
                sp.set(tool_error="unknown tool")
                return json.dumps({"error": f"unknown tool {name}"})
            try:
                result = self.handlers[name](**args)
            except (KeyError, TypeError, ValueError, RuntimeError) as e:
                # errors go back to the model so it can correct itself instead of crashing the run
                sp.set(tool_error=f"{type(e).__name__}: {e}")
                return json.dumps({"error": f"{type(e).__name__}: {e}"})
            text = json.dumps(result, default=str)
            sp.set(result_chars=len(text))
            return text
