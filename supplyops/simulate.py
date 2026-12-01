"""Day-by-day simulation used to score plans, plus the guardrails run before any order is submitted."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .forecast import forecast
from .schemas import Plan, ValidationIssue
from .world import World


@dataclass
class SimResult:
    fill_rate: float
    lost_units: int
    order_cost: float
    holding_cost: float
    lost_margin: float

    @property
    def total_cost(self) -> float:
        return round(self.order_cost + self.holding_cost + self.lost_margin, 2)

    def as_dict(self) -> dict:
        return {"fill_rate": round(self.fill_rate, 4), "lost_units": self.lost_units,
                "order_cost": round(self.order_cost, 2), "holding_cost": round(self.holding_cost, 2),
                "lost_margin": round(self.lost_margin, 2), "total_cost": self.total_cost}


def sample_demand(world: World, horizon_days: int, rng: np.random.Generator,
                  shock: float = 0.15) -> dict[tuple[str, str], np.ndarray]:
    """Future demand: the forecast mean with a random level shift per series and Poisson noise."""
    out = {}
    for key, hist in world.demand_history.items():
        mu = forecast(hist, horizon_days).daily * rng.lognormal(0, shock)
        out[key] = rng.poisson(np.clip(mu, 0, None))
    return out


def simulate(world: World, plan: Plan | None, demand: dict[tuple[str, str], np.ndarray],
             horizon_days: int) -> SimResult:
    stock = {(s, w): world.warehouses[w].on_hand[s] for w in world.warehouses for s in world.skus}
    arrivals: dict[int, list[tuple[str, str, int]]] = {}
    for w, wh in world.warehouses.items():
        for item in wh.inbound:
            arrivals.setdefault(item["arrival_day"], []).append((item["sku"], w, item["qty"]))
    order_cost = 0.0
    if plan:
        for line in plan.lines:
            order_cost += line.total_cost
            arrivals.setdefault(line.arrival_day, []).append((line.sku, line.destination, line.quantity))
            if line.kind == "TO":  # stock leaves the source today
                stock[(line.sku, line.source)] -= line.quantity
    demanded = served = 0
    holding = lost_margin = 0.0
    for day in range(1, horizon_days + 1):
        for sku, w, q in arrivals.get(day, []):
            stock[(sku, w)] += q
        for (sku, w), d in demand.items():
            want = int(d[day - 1])
            have = max(stock[(sku, w)], 0)
            sold = min(want, have)
            stock[(sku, w)] -= sold
            demanded += want
            served += sold
            lost_margin += (want - sold) * world.lost_sale_penalty[sku]
        holding += sum(max(v, 0) for v in stock.values()) * world.holding_cost_per_unit_day
    return SimResult(served / max(demanded, 1), demanded - served, order_cost, holding, lost_margin)


def min_max_baseline(world: World, horizon_days: int) -> Plan:
    """What a planner with a spreadsheet often does: top each warehouse up to 21 days of average
    sales from the nearest factory, ignoring capacity and transfers."""
    from .schemas import OrderLine
    lines = []
    for (sku, w), hist in world.demand_history.items():
        avg = hist[-28:].mean()
        inbound = sum(i["qty"] for i in world.warehouses[w].inbound if i["sku"] == sku)
        position = world.warehouses[w].on_hand[sku] + inbound
        if position < avg * 14:
            f = min(world.factories, key=lambda f: world.freight[(f, w)][1])
            case = world.skus[sku].case_size
            q = int(np.ceil((avg * 35 - position) / case) * case)
            lines.append(OrderLine(kind="PO", sku=sku, source=f, destination=w, quantity=q,
                                   unit_cost=world.factories[f].unit_cost[sku],
                                   freight_per_unit=world.freight[(f, w)][0],
                                   arrival_day=world.factories[f].lead_time_days + world.freight[(f, w)][1]))
    return Plan(plan_id="baseline-min-max", horizon_days=horizon_days, service_level=0.0, lines=lines,
                expected_shortfall_units=0, total_cost=round(sum(l.total_cost for l in lines), 2))


def validate(world: World, plan: Plan, budget: float | None = None) -> list[ValidationIssue]:
    """Hard checks before anything leaves the system. Errors block submission."""
    issues: list[ValidationIssue] = []
    by_fac: dict[tuple[str, str], int] = {}
    for l in plan.lines:
        if l.sku not in world.skus:
            issues.append(ValidationIssue(severity="error", message=f"unknown SKU {l.sku}"))
            continue
        if l.quantity <= 0:
            issues.append(ValidationIssue(severity="error", message=f"non-positive quantity on {l.sku}"))
        if l.quantity % world.skus[l.sku].case_size:
            issues.append(ValidationIssue(severity="error",
                                          message=f"{l.sku} qty {l.quantity} is not a multiple of case "
                                                  f"size {world.skus[l.sku].case_size}"))
        if l.kind == "PO":
            by_fac[(l.source, l.sku)] = by_fac.get((l.source, l.sku), 0) + l.quantity
        if l.kind == "TO" and l.quantity > world.warehouses[l.source].on_hand[l.sku]:
            issues.append(ValidationIssue(severity="error",
                                          message=f"transfer of {l.quantity} {l.sku} exceeds on hand at {l.source}"))
    for (f, s), q in by_fac.items():
        cap = world.effective_capacity(f, s, plan.horizon_days)
        if q > cap * 1.05:
            issues.append(ValidationIssue(severity="error", message=f"{f} {s}: {q} units over capacity {cap}"))
        elif q > cap:
            issues.append(ValidationIssue(severity="warning", message=f"{f} {s}: {q} units within 5% over capacity {cap}"))
        if q < world.skus[s].moq_units:
            issues.append(ValidationIssue(severity="error", message=f"{f} {s}: {q} below MOQ {world.skus[s].moq_units}"))
    if budget is not None and plan.total_cost > budget:
        issues.append(ValidationIssue(severity="warning",
                                      message=f"plan cost {plan.total_cost:,.0f} exceeds approval budget {budget:,.0f}"))
    return issues
