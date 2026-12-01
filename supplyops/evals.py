"""Evaluation pipelines.

extraction: field-level and exact-match accuracy on a labelled set of supplier emails, plus
            latency and cost per model, so a prompt or model change is a measured decision.
planning:   runs the full agent on several seeded networks and scores what it submitted in
            simulation against doing nothing and a min-max reorder baseline.
select:     picks the cheapest model that clears an accuracy bar on the extraction eval.
"""
from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path

import numpy as np

from .extract import llm_extract, rules_extract
from .llm import LLM, load_prices
from .tracing import Tracer, summarize

FIELDS = ["supplier", "update_type", "po_number", "sku", "quantity", "delay_days", "new_date",
          "capacity_pct_change", "price_pct_change", "effective_weeks", "needs_human_review"]
GOLDEN = Path(__file__).resolve().parent.parent / "evals" / "supplier_emails.jsonl"


def _norm(field: str, v):
    if v is None:
        return False if field == "needs_human_review" else None
    if isinstance(v, date):
        return v.isoformat()
    if hasattr(v, "value"):
        return v.value
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def load_golden(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def eval_extraction(llm: LLM | None, golden: list[dict] | None = None, tracer: Tracer | None = None) -> dict:
    """llm=None scores the rules baseline."""
    golden = golden or load_golden()
    tracer = tracer or Tracer.null()
    rows, per_field = [], {f: [0, 0] for f in FIELDS}
    t0 = time.perf_counter()
    for g in golden:
        with tracer.span("eval.extract_one", email_id=g["id"]):
            u = rules_extract(g["text"]) if llm is None else llm_extract(llm, g["text"], tracer)
        pred = json.loads(u.model_dump_json())
        wrong = []
        for f in FIELDS:
            ok = _norm(f, pred.get(f)) == _norm(f, g["label"].get(f))
            per_field[f][0] += ok
            per_field[f][1] += 1
            if not ok:
                wrong.append({"field": f, "expected": g["label"].get(f), "got": pred.get(f)})
        rows.append({"id": g["id"], "exact": not wrong, "errors": wrong})
    summary = summarize(tracer.records)
    n = len(golden)
    return {
        "model": "rules" if llm is None else llm.name,
        "emails": n,
        "exact_match": round(sum(r["exact"] for r in rows) / n, 4),
        "field_accuracy": round(sum(v[0] for v in per_field.values()) / sum(v[1] for v in per_field.values()), 4),
        "per_field": {f: round(v[0] / v[1], 3) for f, v in per_field.items()},
        "type_accuracy": round(per_field["update_type"][0] / n, 4),
        "seconds": round(time.perf_counter() - t0, 2),
        "cost_usd": round(sum(m["cost_usd"] for m in summary["by_model"].values()), 6),
        "llm_latency_p95_s": summary["llm_latency_p95_s"],
        "invalid_outputs": summary["extract_invalid_outputs"],
        "fallbacks": summary["extract_fallbacks"],
        "failures": [r for r in rows if not r["exact"]],
    }


def select_model(leaderboard: list[dict], min_exact: float = 0.85) -> dict | None:
    """Cheapest model that clears the bar; ties broken by p95 latency. Models with unknown price
    sort after priced ones so a missing price is never mistaken for free."""
    prices = load_prices()
    ok = [r for r in leaderboard if r["exact_match"] >= min_exact]
    if not ok:
        return None
    return sorted(ok, key=lambda r: (r["model"] not in prices and r["model"] not in ("rules", "scripted"),
                                     r["cost_usd"], r["llm_latency_p95_s"]))[0]


def eval_planning(make_llm, seeds: list[int], scenarios: int = 20, runs_dir: Path = Path("runs")) -> dict:
    from .agent import AgentState, PlanningAgent
    from .scenario import demo
    from .simulate import min_max_baseline, sample_demand, simulate

    results = []
    for seed in seeds:
        world, inbox = demo(seed)
        tracer = Tracer.for_run(runs_dir)
        state = AgentState(world=world.copy(), inbox=inbox, outbox_dir=runs_dir / tracer.run_id / "outbox")
        agent = PlanningAgent(make_llm(), state, tracer)
        summary_text = agent.run()
        if not state.submitted:
            results.append({"seed": seed, "submitted": False, "final": summary_text})
            continue
        plan = state.plans[state.submitted[-1]]
        w = state.world  # world after supplier updates were applied: that is the reality to score against
        base = min_max_baseline(w, plan.horizon_days)
        sims = {"agent": [], "min_max": [], "do_nothing": []}
        for i in range(scenarios):
            d = sample_demand(w, plan.horizon_days, np.random.default_rng(50_000 + seed * 100 + i))
            sims["agent"].append(simulate(w, plan, d, plan.horizon_days))
            sims["min_max"].append(simulate(w, base, d, plan.horizon_days))
            sims["do_nothing"].append(simulate(w, None, d, plan.horizon_days))
        results.append({"seed": seed, "submitted": True, "run_id": tracer.run_id,
                        "emails_applied": len(state.applied), "emails_to_human": len(state.review_queue),
                        **{f"{k}_fill_rate": round(float(np.mean([r.fill_rate for r in v])), 4) for k, v in sims.items()},
                        **{f"{k}_cost": round(float(np.mean([r.total_cost for r in v])), 0) for k, v in sims.items()},
                        "trace": summarize(tracer.records)})
    ok = [r for r in results if r["submitted"]]
    agg = {}
    if ok:
        for k in ("agent", "min_max", "do_nothing"):
            agg[f"{k}_fill_rate"] = round(float(np.mean([r[f"{k}_fill_rate"] for r in ok])), 4)
            agg[f"{k}_cost"] = round(float(np.mean([r[f"{k}_cost"] for r in ok])), 0)
        agg["cost_saving_vs_min_max"] = round(1 - agg["agent_cost"] / agg["min_max_cost"], 4)
    return {"runs": len(results), "submitted": len(ok), "aggregate": agg, "per_seed": results}
