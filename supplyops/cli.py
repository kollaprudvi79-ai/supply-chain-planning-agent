"""Command line entry points.

  supplyops plan        run one daily planning cycle (default model: scripted, no API key needed)
  supplyops eval-extract --models scripted,openai:gpt-4o-mini,anthropic:<model>
  supplyops eval-plan   --seeds 1,2,3,4,5
  supplyops trace       runs/<run_id>/trace.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .llm import get_llm


def _plan(a) -> None:
    from .agent import AgentState, PlanningAgent
    from .scenario import demo
    from .tracing import Tracer, summarize

    world, inbox = demo(a.seed)
    tracer = Tracer.for_run(a.runs_dir)
    state = AgentState(world=world, inbox=inbox, outbox_dir=Path(a.runs_dir) / tracer.run_id / "outbox",
                       approval_budget=a.budget)
    extractor = get_llm(a.extract_model) if a.extract_model else None
    agent = PlanningAgent(get_llm(a.model), state, tracer, extractor_llm=extractor)
    print(agent.run())
    print("\nApplied supplier updates:")
    for r in state.applied:
        print(f"  {r['email_id']}: {r['change']}")
    for r in state.review_queue:
        print(f"  {r['email_id']}: sent to human review")
    print(f"\nTrace: {tracer.path}")
    print(json.dumps(summarize(tracer.records), indent=2))


def _eval_extract(a) -> None:
    from .evals import eval_extraction, select_model
    board = []
    for spec in a.models.split(","):
        spec = spec.strip()
        r = eval_extraction(None if spec == "rules" else get_llm(spec))
        board.append(r)
        print(f"{r['model']:<40} exact {r['exact_match']:.1%}  fields {r['field_accuracy']:.1%}  "
              f"type {r['type_accuracy']:.1%}  p95 {r['llm_latency_p95_s']}s  cost ${r['cost_usd']}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(board, indent=2, default=str))
    pick = select_model(board, a.min_exact)
    print(f"\nSelected for extraction (exact >= {a.min_exact:.0%}): {pick['model'] if pick else 'none clears the bar'}")
    print(f"Full results with every miss: {out}")


def _eval_plan(a) -> None:
    from .evals import eval_planning
    seeds = [int(s) for s in a.seeds.split(",")]
    r = eval_planning(lambda: get_llm(a.model), seeds, a.scenarios, Path(a.runs_dir))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2, default=str))
    print(json.dumps(r["aggregate"], indent=2))
    print(f"{r['submitted']}/{r['runs']} runs submitted a plan. Details: {out}")


def _trace(a) -> None:
    from .tracing import load, summarize
    print(json.dumps(summarize(load(a.path)), indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="supplyops")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("plan", help="run one planning cycle")
    s.add_argument("--model", default="scripted")
    s.add_argument("--extract-model", default=None, help="separate, usually cheaper, model for email extraction")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--budget", type=float, default=250_000.0, help="plans above this wait for human approval")
    s.add_argument("--runs-dir", default="runs")
    s.set_defaults(fn=_plan)

    s = sub.add_parser("eval-extract", help="score extraction models on the labelled email set")
    s.add_argument("--models", default="rules,scripted")
    s.add_argument("--min-exact", type=float, default=0.85)
    s.add_argument("--out", default="reports/extraction_leaderboard.json")
    s.set_defaults(fn=_eval_extract)

    s = sub.add_parser("eval-plan", help="run the agent on several seeded networks and score the plans")
    s.add_argument("--model", default="scripted")
    s.add_argument("--seeds", default="1,2,3,4,5")
    s.add_argument("--scenarios", type=int, default=20)
    s.add_argument("--runs-dir", default="runs")
    s.add_argument("--out", default="reports/planning_eval.json")
    s.set_defaults(fn=_eval_plan)

    s = sub.add_parser("trace", help="summarize a trace file")
    s.add_argument("path")
    s.set_defaults(fn=_trace)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
