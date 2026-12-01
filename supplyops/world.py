"""A small, seeded consumer-goods network: SKUs, co-manufacturers, warehouses and demand history.

The data is synthetic on purpose so anyone can run the project end to end. It still has the
things that make real planning hard: weekly seasonality, trend, promo spikes, lead times,
minimum order quantities, case packs and capacity limits that can change mid-plan.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SKU:
    code: str
    name: str
    case_size: int
    moq_units: int


@dataclass
class Factory:
    id: str
    name: str
    lead_time_days: int
    unit_cost: dict[str, float]          # sku -> cost per unit
    weekly_capacity: dict[str, int]      # sku -> units per week
    capacity_factor: float = 1.0         # 0.6 means a 40% cut
    capacity_factor_weeks: int = 0


@dataclass
class Warehouse:
    id: str
    city: str
    on_hand: dict[str, int]
    inbound: list[dict] = field(default_factory=list)  # {po, sku, qty, arrival_day, source}


@dataclass
class World:
    skus: dict[str, SKU]
    factories: dict[str, Factory]
    warehouses: dict[str, Warehouse]
    freight: dict[tuple[str, str], tuple[float, int]]   # (factory|wh, wh) -> (cost/unit, transit days)
    demand_history: dict[tuple[str, str], np.ndarray]   # (sku, wh) -> daily units, oldest first
    holding_cost_per_unit_day: float = 0.01
    lost_sale_penalty: dict[str, float] = field(default_factory=dict)  # sku -> margin lost per unit
    seed: int = 0

    def copy(self) -> "World":
        return copy.deepcopy(self)

    def effective_capacity(self, factory_id: str, sku: str, horizon_days: int) -> int:
        f = self.factories[factory_id]
        weeks = horizon_days / 7
        cut_weeks = min(weeks, f.capacity_factor_weeks) if f.capacity_factor != 1.0 else 0
        units = f.weekly_capacity.get(sku, 0) * (cut_weeks * f.capacity_factor + (weeks - cut_weeks))
        return int(units)

    def find_inbound(self, po: str) -> tuple[Warehouse, dict] | None:
        for wh in self.warehouses.values():
            for item in wh.inbound:
                if item["po"] == po:
                    return wh, item
        return None


SKU_DEFS = [
    ("BAR-CHOC-12", "Protein bar, chocolate, 12 pack", 24, 1200, 2.10, 6.0),
    ("BAR-PNUT-12", "Protein bar, peanut butter, 12 pack", 24, 1200, 2.25, 6.0),
    ("SHAKE-VAN-4", "Ready-to-drink shake, vanilla, 4 pack", 12, 900, 3.40, 7.5),
    ("SHAKE-COF-4", "Ready-to-drink shake, coffee, 4 pack", 12, 900, 3.55, 7.5),
    ("PWD-WHEY-2LB", "Whey powder, 2 lb tub", 6, 600, 9.80, 14.0),
    ("GUMMY-ELEC-30", "Electrolyte gummies, 30 count", 48, 2400, 1.30, 4.0),
]

WAREHOUSES = [("WH-NJ", "Edison, NJ"), ("WH-TX", "Dallas, TX"), ("WH-CA", "Ontario, CA")]


def make_world(seed: int = 7, history_days: int = 182) -> World:
    rng = np.random.default_rng(seed)
    skus = {c: SKU(c, n, case, moq) for c, n, case, moq, _, _ in SKU_DEFS}
    base_cost = {d[0]: d[4] for d in SKU_DEFS}
    margin = {d[0]: d[5] for d in SKU_DEFS}

    factories = {
        "FAC-A": Factory("FAC-A", "Midwest Co-Man (Columbus, OH)", 10,
                         {s: round(c * 1.00, 2) for s, c in base_cost.items()},
                         {s: 5200 for s in skus}),
        "FAC-B": Factory("FAC-B", "Desert Co-Pack (Phoenix, AZ)", 14,
                         {s: round(c * 0.93, 2) for s, c in base_cost.items()},
                         {s: 3600 for s in skus}),
    }

    freight = {
        ("FAC-A", "WH-NJ"): (0.18, 3), ("FAC-A", "WH-TX"): (0.22, 3), ("FAC-A", "WH-CA"): (0.34, 5),
        ("FAC-B", "WH-NJ"): (0.36, 5), ("FAC-B", "WH-TX"): (0.20, 2), ("FAC-B", "WH-CA"): (0.15, 2),
    }
    for a in WAREHOUSES:
        for b in WAREHOUSES:
            if a[0] != b[0]:
                freight[(a[0], b[0])] = (0.28, 4)

    demand: dict[tuple[str, str], np.ndarray] = {}
    wh_scale = {"WH-NJ": 1.25, "WH-TX": 0.9, "WH-CA": 1.05}
    sku_base = {"BAR-CHOC-12": 260, "BAR-PNUT-12": 190, "SHAKE-VAN-4": 140, "SHAKE-COF-4": 120,
                "PWD-WHEY-2LB": 55, "GUMMY-ELEC-30": 300}
    t = np.arange(history_days)
    for s in skus:
        for w, _city in WAREHOUSES:
            level = sku_base[s] * wh_scale[w]
            trend = 1 + rng.uniform(-0.15, 0.35) * t / history_days
            weekly = 1 + 0.18 * np.sin(2 * np.pi * (t % 7) / 7 + rng.uniform(0, 2 * np.pi))
            promo = np.ones(history_days)
            for start in rng.choice(history_days - 7, size=3, replace=False):
                promo[start:start + 5] *= rng.uniform(1.5, 2.2)
            mu = level * trend * weekly * promo
            demand[(s, w)] = rng.poisson(mu).astype(float)

    warehouses = {}
    po_counter = 1040
    for w, city in WAREHOUSES:
        on_hand = {}
        inbound = []
        for s in skus:
            recent = demand[(s, w)][-28:].mean()
            on_hand[s] = int(recent * rng.uniform(6, 16))
            if rng.random() < 0.5:
                po_counter += 1
                src = "FAC-A" if rng.random() < 0.5 else "FAC-B"
                qty = int(recent * 10 // skus[s].case_size * skus[s].case_size)
                inbound.append({"po": f"PO-{po_counter}", "sku": s, "qty": qty,
                                "arrival_day": int(rng.integers(3, 12)), "source": src})
        warehouses[w] = Warehouse(w, city, on_hand, inbound)

    return World(skus, factories, warehouses, freight, demand,
                 lost_sale_penalty=margin, seed=seed)
