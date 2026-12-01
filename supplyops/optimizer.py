"""Production and transfer planning as a linear program (scipy HiGHS).

For every SKU and warehouse the optimizer covers forecast demand over the horizon plus safety
stock, net of on-hand and inbound stock that arrives in time. It chooses how much each
co-manufacturer makes for each warehouse and which warehouse-to-warehouse transfers to make,
at minimum landed cost, within factory capacity. Unmet need is allowed but penalised at the
lost margin, so the plan says where it will fall short instead of silently failing.

After the LP, quantities are rounded up to case packs and factory minimum order quantities.
"""
from __future__ import annotations

import itertools
import uuid

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from .forecast import forecast
from .schemas import OrderLine, Plan
from .world import World


def net_requirements(world: World, horizon_days: int, service_level: float) -> dict:
    """Need per (sku, wh): forecast + safety stock - on hand - inbound arriving inside the horizon."""
    z = float(norm.ppf(service_level))
    out = {}
    for (sku, wh), hist in world.demand_history.items():
        fc = forecast(hist, horizon_days)
        safety = z * fc.resid_std * np.sqrt(horizon_days)
        inbound = sum(i["qty"] for i in world.warehouses[wh].inbound
                      if i["sku"] == sku and i["arrival_day"] <= horizon_days)
        available = world.warehouses[wh].on_hand[sku] + inbound
        out[(sku, wh)] = {
            "forecast": fc.total, "safety": float(safety), "available": available,
            "need": fc.total + safety - available, "method": fc.method, "wape": fc.wape,
        }
    return out


def optimize(world: World, horizon_days: int = 28, service_level: float = 0.95) -> Plan:
    req = net_requirements(world, horizon_days, service_level)
    skus, whs, facs = list(world.skus), list(world.warehouses), list(world.factories)

    # variables: x[f,s,w] production, t[a,b,s] transfers, u[s,w] unmet need
    x_idx = list(itertools.product(facs, skus, whs))
    t_idx = [(a, b, s) for a in whs for b in whs if a != b for s in skus]
    u_idx = list(itertools.product(skus, whs))
    n = len(x_idx) + len(t_idx) + len(u_idx)
    pos = {("x",) + k: i for i, k in enumerate(x_idx)}
    pos.update({("t",) + k: len(x_idx) + i for i, k in enumerate(t_idx)})
    pos.update({("u",) + k: len(x_idx) + len(t_idx) + i for i, k in enumerate(u_idx)})

    c = np.zeros(n)
    for f, s, w in x_idx:
        c[pos[("x", f, s, w)]] = world.factories[f].unit_cost[s] + world.freight[(f, w)][0]
    for a, b, s in t_idx:
        c[pos[("t", a, b, s)]] = world.freight[(a, b)][0]
    for s, w in u_idx:
        c[pos[("u", s, w)]] = world.lost_sale_penalty[s]

    A, b_ub = [], []
    # capacity: sum_w x[f,s,w] <= cap
    for f in facs:
        for s in skus:
            row = np.zeros(n)
            for w in whs:
                row[pos[("x", f, s, w)]] = 1
            A.append(row)
            b_ub.append(world.effective_capacity(f, s, horizon_days))
    # coverage: -(sum_f x + in - out + u) <= -need
    for s in skus:
        for w in whs:
            row = np.zeros(n)
            for f in facs:
                row[pos[("x", f, s, w)]] = -1
            for a in whs:
                if a != w:
                    row[pos[("t", a, w, s)]] = -1
                    row[pos[("t", w, a, s)]] = 1
            row[pos[("u", s, w)]] = -1
            A.append(row)
            b_ub.append(-max(req[(s, w)]["need"], 0.0))
    # transfers out of a warehouse only from its surplus
    for s in skus:
        for a in whs:
            row = np.zeros(n)
            for b in whs:
                if a != b:
                    row[pos[("t", a, b, s)]] = 1
            A.append(row)
            b_ub.append(max(-req[(s, a)]["need"], 0.0))

    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b_ub), bounds=[(0, None)] * n, method="highs")
    if not res.success:
        raise RuntimeError(f"optimizer failed: {res.message}")
    v = res.x

    lines: list[OrderLine] = []
    notes: list[str] = []
    for f, s in itertools.product(facs, skus):
        qtys = {w: v[pos[("x", f, s, w)]] for w in whs}
        total = sum(qtys.values())
        if total < 1:
            continue
        sku = world.skus[s]
        cap = world.effective_capacity(f, s, horizon_days)
        for w, q in qtys.items():
            if q < 1:
                continue
            q = int(np.ceil(q / sku.case_size) * sku.case_size)
            lines.append(OrderLine(kind="PO", sku=s, source=f, destination=w, quantity=q,
                                   unit_cost=world.factories[f].unit_cost[s],
                                   freight_per_unit=world.freight[(f, w)][0],
                                   arrival_day=world.factories[f].lead_time_days + world.freight[(f, w)][1]))
        po_total = sum(l.quantity for l in lines if l.source == f and l.sku == s)
        if po_total < sku.moq_units:
            bump = sku.moq_units - po_total
            biggest = max((l for l in lines if l.source == f and l.sku == s), key=lambda l: l.quantity)
            biggest.quantity += int(np.ceil(bump / sku.case_size) * sku.case_size)
            notes.append(f"{f} {s}: raised to MOQ {sku.moq_units} units")
        if sum(l.quantity for l in lines if l.source == f and l.sku == s) > cap:
            notes.append(f"{f} {s}: case/MOQ rounding exceeds capacity {cap}, needs supplier confirmation")
    for a, b, s in t_idx:
        q = v[pos[("t", a, b, s)]]
        if q >= 1:
            q = int(np.floor(q / world.skus[s].case_size) * world.skus[s].case_size)
            if q > 0:
                lines.append(OrderLine(kind="TO", sku=s, source=a, destination=b, quantity=q,
                                       unit_cost=0.0, freight_per_unit=world.freight[(a, b)][0],
                                       arrival_day=world.freight[(a, b)][1]))
    shortfall = int(sum(v[pos[("u", s, w)]] for s, w in u_idx))
    if shortfall:
        notes.append(f"{shortfall} units of need cannot be covered within capacity over {horizon_days} days")
    late = [l for l in lines if l.arrival_day > horizon_days]
    if late:
        notes.append(f"{len(late)} lines arrive after the horizon")
    return Plan(plan_id=f"plan-{uuid.uuid4().hex[:8]}", horizon_days=horizon_days, service_level=service_level,
                lines=lines, expected_shortfall_units=shortfall,
                total_cost=round(sum(l.total_cost for l in lines), 2), notes=notes)
