"""Typed objects shared by the agent, the optimizer and the evals."""
from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class UpdateType(str, Enum):
    DELAY = "delay"
    CAPACITY_CHANGE = "capacity_change"
    PRICE_CHANGE = "price_change"
    CANCELLATION = "cancellation"
    CONFIRMATION = "confirmation"
    OTHER = "other"


class SupplierUpdate(BaseModel):
    """Structured version of a free-text supplier email."""

    supplier: Optional[str] = Field(None, description="Factory id (e.g. 'FAC-A') or supplier name as written")
    update_type: UpdateType
    po_number: Optional[str] = Field(None, description="Purchase order number, normalized like 'PO-1042'")
    sku: Optional[str] = Field(None, description="SKU code exactly as in the catalog, e.g. 'BAR-CHOC-12'")
    quantity: Optional[int] = Field(None, description="Quantity in units (convert cases to units)")
    delay_days: Optional[int] = Field(None, description="Days later than originally promised")
    new_date: Optional[date] = Field(None, description="New ship or delivery date, ISO format")
    capacity_pct_change: Optional[float] = Field(None, description="e.g. -40 for a 40% capacity cut")
    price_pct_change: Optional[float] = Field(None, description="e.g. 5 for a 5% price increase")
    effective_weeks: Optional[int] = Field(None, description="How many weeks the change lasts, if stated")
    needs_human_review: bool = Field(False, description="True if the email is ambiguous or contradictory")

    @field_validator("po_number")
    @classmethod
    def _norm_po(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return v
        digits = "".join(ch for ch in v if ch.isdigit())
        return f"PO-{digits}" if digits else v.strip().upper()


class OrderLine(BaseModel):
    kind: str = Field(description="'PO' (production order at a factory) or 'TO' (transfer between warehouses)")
    sku: str
    source: str
    destination: str
    quantity: int
    unit_cost: float
    freight_per_unit: float
    arrival_day: int = Field(description="Days from today until the goods are available at the destination")

    @property
    def total_cost(self) -> float:
        return round(self.quantity * (self.unit_cost + self.freight_per_unit), 2)


class Plan(BaseModel):
    plan_id: str
    horizon_days: int
    service_level: float
    lines: list[OrderLine]
    expected_shortfall_units: int
    total_cost: float
    notes: list[str] = []


class ValidationIssue(BaseModel):
    severity: str  # "error" | "warning"
    message: str
