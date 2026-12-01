"""Turn messy supplier emails into SupplierUpdate objects.

Two extractors share one output type:
  * rules_extract: regex baseline, no model, used offline and as the floor every model must beat
  * llm_extract: JSON-mode prompt, pydantic validation, one repair retry that feeds the
    validation error back to the model, and grounding against the SKU and PO catalog so a
    hallucinated code is flagged for human review instead of flowing into the plan
"""
from __future__ import annotations

import json
import re
from datetime import date

from pydantic import ValidationError

from .llm import LLM
from .schemas import SupplierUpdate, UpdateType
from .tracing import Tracer
from .world import SKU_DEFS

SKU_CODES = [d[0] for d in SKU_DEFS]
CASE_SIZES = {d[0]: d[2] for d in SKU_DEFS}
SUPPLIER_ALIASES = {"FAC-A": ["fac-a", "midwest", "columbus"], "FAC-B": ["fac-b", "desert", "phoenix"]}
MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
                                      "oct", "nov", "dec"], 1)}
WORD_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "a couple of": 2, "a": 1}

SYSTEM_PROMPT = f"""You read emails from co-manufacturers and suppliers of a consumer-goods brand and
return one JSON object describing the operational change. Fields:
supplier ("FAC-A" = Midwest Co-Man, Columbus OH; "FAC-B" = Desert Co-Pack, Phoenix AZ; else the name as written),
update_type (one of {[t.value for t in UpdateType]}), po_number ("PO-1234" form), sku (one of {SKU_CODES}),
quantity (units; convert cases using case sizes {CASE_SIZES}), delay_days, new_date (YYYY-MM-DD),
capacity_pct_change (negative for cuts), price_pct_change, effective_weeks, needs_human_review.
Use null for anything the email does not state. Never guess a SKU or PO number. If the email is
ambiguous or contradicts itself, set needs_human_review to true. Output JSON only."""


def _supplier(text: str) -> str | None:
    low = text.lower()
    for fid, names in SUPPLIER_ALIASES.items():
        if any(n in low for n in names):
            return fid
    return None


def _num(token: str) -> int | None:
    token = token.lower().strip()
    if token.isdigit():
        return int(token)
    return WORD_NUM.get(token)


def rules_extract(text: str, today: date = date(2026, 12, 1)) -> SupplierUpdate:
    low = text.lower()
    po = re.search(r"\bp\.?\s?o\.?\s*(?:#|no\.?|number)?\s*-?\s*(\d{3,6})\b", low)
    sku = next((s for s in SKU_CODES if s.lower() in low), None)

    qty = None
    m = re.search(r"([\d,]+)\s*(cases|cs)\b", low)
    if m and sku:
        qty = int(m.group(1).replace(",", "")) * CASE_SIZES[sku]
    else:
        m = re.search(r"([\d,]{3,})\s*(units|pcs|pieces|ea)\b", low)
        if m:
            qty = int(m.group(1).replace(",", ""))

    delay = None
    m = re.search(r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a couple of|a)\s*(day|week)s?\s*"
                  r"(late|delay|behind|later|push)", low) or \
        re.search(r"(?:delay(?:ed)?|push(?:ed)?(?: out| back)?|slip(?:ped|s)?)\s*(?:of|by)?\s*"
                  r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a couple of|a)\s*(day|week)", low)
    if m:
        n = _num(m.group(1))
        if n is not None:
            delay = n * (7 if m.group(2) == "week" else 1)

    new_date = None
    m = re.search(r"\b(20\d\d)-(\d\d)-(\d\d)\b", text)
    if m:
        new_date = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    else:
        m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})\b", low)
        if m:
            month = MONTHS[m.group(1)]
            new_date = date(today.year + (month < today.month), month, int(m.group(2)))

    pct = re.search(r"(\d+(?:\.\d+)?)\s*%", low)
    cap = price = None
    weeks = None
    w = re.search(r"(?:next|for|over the next)\s*(\d+|one|two|three|four|five|six)\s*weeks", low)
    if w:
        weeks = _num(w.group(1))

    if re.search(r"cancel", low):
        kind = UpdateType.CANCELLATION
    elif pct and re.search(r"capacity|line|throughput|output|run rate|shifts?", low):
        kind = UpdateType.CAPACITY_CHANGE
        cap = -float(pct.group(1)) if re.search(r"down|cut|reduc|lower|lose|drop|only", low) else float(pct.group(1))
    elif pct and re.search(r"price|cost|increase|surcharge|pricing", low):
        kind = UpdateType.PRICE_CHANGE
        price = -float(pct.group(1)) if re.search(r"decrease|reduc|discount|lower", low) else float(pct.group(1))
    elif not delay and re.search(r"\bmight\b|\bmaybe\b|\bmay be\b|not sure|will confirm|will advise|let's talk|on a call", low):
        kind = UpdateType.OTHER
    elif delay or re.search(r"\bdelay|\blate\b|behind|slip|push", low):
        kind = UpdateType.DELAY
    elif re.search(r"confirm|on track|on schedule|as planned", low):
        kind = UpdateType.CONFIRMATION
    else:
        kind = UpdateType.OTHER

    return SupplierUpdate(supplier=_supplier(text), update_type=kind, po_number=po.group(1) if po else None,
                          sku=sku, quantity=qty, delay_days=delay, new_date=new_date,
                          capacity_pct_change=cap, price_pct_change=price, effective_weeks=weeks,
                          needs_human_review=kind == UpdateType.OTHER
                          or (kind in (UpdateType.DELAY, UpdateType.CANCELLATION) and po is None))


def _ground(u: SupplierUpdate, known_pos: set[str] | None) -> SupplierUpdate:
    """Flag anything the model returned that does not exist in our catalog."""
    if u.sku and u.sku not in SKU_CODES:
        u.needs_human_review = True
    if known_pos is not None and u.po_number and u.po_number not in known_pos:
        u.needs_human_review = True
    return u


def llm_extract(llm: LLM, text: str, tracer: Tracer | None = None,
                known_pos: set[str] | None = None) -> SupplierUpdate:
    tracer = tracer or Tracer.null()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": f"EMAIL:\n{text}"}]
    for attempt in range(2):
        with tracer.span("llm.extract", attempt=attempt) as sp:
            r = llm.chat(messages, json_mode=True, task="extract")
            sp.record_llm(r)
        raw = (r.content or "").strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.M).strip()
        try:
            return _ground(SupplierUpdate.model_validate(json.loads(raw)), known_pos)
        except (json.JSONDecodeError, ValidationError) as e:
            tracer.event("extract.invalid_output", error=str(e)[:300])
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That was not valid. Error: {str(e)[:500]}. "
                                                     "Return only the corrected JSON object."}]
    fallback = rules_extract(text)
    fallback.needs_human_review = True
    tracer.event("extract.fallback_to_rules")
    return fallback
