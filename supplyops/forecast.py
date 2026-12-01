"""Demand forecasting with automatic model selection by backtest.

Three candidates, picked per SKU and warehouse by WAPE on a 28-day holdout:
  * moving average of the last 28 days
  * seasonal naive (same weekday, average of the last 4 weeks)
  * Holt linear trend with multiplicative day-of-week indices
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Forecast:
    method: str
    daily: np.ndarray        # point forecast for each day of the horizon
    resid_std: float         # std of daily backtest errors, used for safety stock
    wape: float              # backtest weighted absolute percentage error

    @property
    def total(self) -> float:
        return float(self.daily.sum())


def _moving_average(y: np.ndarray, h: int) -> np.ndarray:
    return np.full(h, y[-28:].mean())


def _seasonal_naive(y: np.ndarray, h: int) -> np.ndarray:
    weeks = y[-28:].reshape(4, 7).mean(axis=0)
    return np.array([weeks[i % 7] for i in range(h)])


def _holt_dow(y: np.ndarray, h: int, alpha: float = 0.2, beta: float = 0.05) -> np.ndarray:
    n = len(y)
    idx = np.ones(7)
    if n >= 56:
        recent = y[-56:]
        idx = np.array([recent[i::7].mean() for i in range(7)]) / max(recent.mean(), 1e-9)
    des = np.array([y[i] / max(idx[(i - n) % 7], 1e-9) for i in range(n)])
    level, trend = des[0], 0.0
    for v in des[1:]:
        prev = level
        level = alpha * v + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
    out = np.array([(level + (k + 1) * trend) * idx[k % 7] for k in range(h)])
    return np.clip(out, 0, None)


METHODS = {"moving_average": _moving_average, "seasonal_naive": _seasonal_naive, "holt_dow": _holt_dow}


def _wape(actual: np.ndarray, pred: np.ndarray) -> float:
    return float(np.abs(actual - pred).sum() / max(actual.sum(), 1e-9))


def forecast(history: np.ndarray, horizon_days: int, holdout: int = 28) -> Forecast:
    train, test = history[:-holdout], history[-holdout:]
    best = None
    for name, fn in METHODS.items():
        pred = fn(train, holdout)
        score = _wape(test, pred)
        if best is None or score < best[1]:
            best = (name, score, float(np.std(test - pred)))
    name, score, resid = best
    return Forecast(name, METHODS[name](history, horizon_days), resid, score)
