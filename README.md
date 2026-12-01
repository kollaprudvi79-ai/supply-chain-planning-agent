# supplyops-agent

An LLM agent that runs the daily planning cycle for a consumer-goods brand. It reads supplier
email, updates its model of the network, decides what each co-manufacturer should produce and
which warehouses should transfer stock, checks the plan in simulation, and submits purchase
and transfer orders, or holds them for a human when guardrails say so.

The design rule: **the LLM decides, code calculates.** The model chooses which tools to call
and how to react to messy supplier messages. Every quantity and cost comes from a forecaster,
a linear program and a simulator that can be tested.

```mermaid
flowchart LR
    M[Supplier email] -->|LLM extraction<br/>JSON schema, repair retry,<br/>catalog grounding| U[SupplierUpdate]
    U -->|clear| W[(Network model<br/>stock, inbound POs,<br/>capacity, cost)]
    U -->|ambiguous| H[Human review queue]
    A{{Agent loop<br/>tool calling}} --> T1[get_network_state]
    A --> T2[apply_supplier_update]
    A --> T3[forecast_demand]
    A --> T4[run_optimizer<br/>LP, HiGHS]
    A --> T5[simulate_plan<br/>Monte Carlo]
    A --> T6[submit_orders<br/>guardrails]
    T6 -->|valid, under budget| O[Outbox: POs and TOs]
    T6 -->|over budget| P[Pending approval]
    T6 -->|invalid| B[Blocked, error back to model]
    A -.spans, tokens, cost, latency.-> TR[(trace.jsonl)]
```

## Quick start

No API key needed: an offline scripted policy drives the same tool loop a real model does.

```bash
pip install -e ".[dev]"
supplyops plan                      # one planning cycle on the demo network
supplyops eval-extract              # extraction accuracy on 24 labelled supplier emails
supplyops eval-plan --seeds 1,2,3   # full agent on seeded networks, scored in simulation
pytest -q
```

With a model:

```bash
pip install -e ".[openai,anthropic]"
supplyops plan --model anthropic:<model-id> --extract-model openai:<small-model-id>
supplyops eval-extract --models rules,openai:<model-id>,anthropic:<model-id>,openrouter:deepseek/deepseek-chat

# self-hosted: any OpenAI-compatible server (vLLM, Ollama, llama.cpp)
SUPPLYOPS_VLLM_URL=http://localhost:8000/v1 supplyops eval-extract --models vllm:Qwen/Qwen2.5-7B-Instruct
# local Hugging Face model through transformers (extraction only)
pip install -e ".[hf]" && supplyops eval-extract --models hf:Qwen/Qwen2.5-1.5B-Instruct
```

## What a run looks like

```
Read 5 supplier emails and re-planned. Plan plan-25fb71c5: 20 order lines, status submitted.
Simulated fill rate 91.9% vs 78.2% for the min-max baseline.

Applied supplier updates:
  em-001: PO-1042 now arrives day 12 at WH-NJ (+6)
  em-002: FAC-B capacity x0.60 for 3 weeks
  em-003: FAC-A unit cost +4.5% on 6 SKU(s)
  em-004: removed PO-1041 (3744 BAR-CHOC-12) from WH-NJ inbound
  em-005: sent to human review
```

The fifth email ("can we get on a call... some numbers might move") is vague on purpose. It
goes to a person instead of changing the plan.

## Results

**Planning** (`supplyops eval-plan --seeds 1..10 --scenarios 30`): the agent's submitted plan,
scored on the network as it stands after the supplier updates, against the same random demand
draws for every policy.

| Policy | Fill rate | Total cost (orders + holding + lost margin) |
|---|---|---|
| Agent (forecast + LP + simulation check) | 90.8% | $221,908 |
| Min-max reorder, nearest factory | 75.0% | $285,675 |
| Do nothing | 56.5% | $308,087 |

That is 22% lower total cost than the min-max baseline, at a higher fill rate. It is below the
95% service level target. The LP covers the whole horizon in aggregate, so it does not see
stockouts in the first days before new production lands. A time-phased LP (one coverage
constraint per week) is the next change and the eval will show whether it pays off.

**Extraction** (`supplyops eval-extract`): the regex baseline scores 83% exact match and 97%
field accuracy on the 24 labelled emails. Its misses are the cases language models are for:
"add a couple of weeks", a new date that implies a 7-day slip, "may be late or may be early".
Model scores depend on your keys and model versions, so run the command to get them on your
account. The leaderboard records every miss per field, plus latency and cost, in
`reports/extraction_leaderboard.json`.

## Design

**Agent loop** (`agent.py`). Provider-neutral tool calling with JSON-schema tools. Tool
errors (bad arguments, unknown plan id, unknown tool) go back to the model as tool results,
not exceptions, so it can correct itself. A step limit stops runaway loops.

**Extraction** (`extract.py`). JSON mode plus a pydantic schema. If the output does not
validate, the validation error is sent back for one repair attempt. After that it falls back
to the rules baseline and flags the email for review. Any SKU or PO number not in the
catalog is flagged instead of trusted, so a hallucinated PO never moves inventory.

**Model selection** (`evals.select_model`). Picks the cheapest model that clears an
exact-match bar on the extraction eval, breaking ties on p95 latency. Planning and extraction
can use different models (`--extract-model`), so the large model is spent where reasoning
matters. Prices live in `models.json`. A model without a price is never treated as free.

**Optimizer** (`optimizer.py`). Linear program in scipy/HiGHS. Variables are production by
factory, SKU and warehouse; transfers between warehouses; and unmet need, penalised at lost
margin. Constraints are capacity, after any supplier cut, and coverage of forecast plus
safety stock. Transfers can only come out of surplus. After solving, quantities are rounded to
case packs and minimum order quantities, with a note wherever rounding pushes past capacity.

**Forecasting** (`forecast.py`). Moving average, seasonal naive and Holt trend with
day-of-week indices. The model is chosen per SKU and warehouse by WAPE on a 28-day holdout.
Backtest residuals set safety stock.

**Guardrails** (`simulate.validate`). Before anything reaches the outbox the plan is checked
for case multiples, MOQ, capacity (5% tolerance as a warning), transfers that exceed on-hand
stock, and an approval budget. Errors block the plan; a plan over budget waits for a person.

**Observability** (`tracing.py`). Nested spans and events as JSON lines, one file per run.
Each LLM span records model, tokens, cost and latency; each tool span records arguments,
result size and errors. `supplyops trace runs/<id>/trace.jsonl` summarises calls per model,
p50/p95 latency, cost, tool error rate, invalid outputs, fallbacks and guardrail blocks.

**Providers** (`llm.py`). OpenAI and any OpenAI-compatible endpoint: OpenRouter, DeepSeek,
Moonshot, or a self-hosted vLLM or Ollama server. Also Anthropic, with message and tool
format conversion, and local Hugging Face models via transformers. All of them return the
same response type.

## Layout

```
supplyops/
  agent.py       tool-calling loop, tools, applying supplier updates
  extract.py     email to SupplierUpdate: rules baseline and LLM extractor
  forecast.py    forecasting with backtest model selection
  optimizer.py   production and transfer LP
  simulate.py    Monte Carlo scoring, min-max baseline, guardrails
  evals.py       extraction eval, planning eval, model selection
  tracing.py     spans, events, run summaries
  llm.py         provider adapters
  world.py       seeded demo network: 6 SKUs, 2 co-manufacturers, 3 warehouses
  scenario.py    demo inbox tied to the network's real POs
evals/supplier_emails.jsonl   24 labelled supplier emails
tests/                        17 tests, including failure paths with a fake LLM
```

The demo network is synthetic so the project runs anywhere. It still has weekly seasonality,
trend, promo spikes, lead times, MOQs, case packs and capacity that changes mid-plan.
