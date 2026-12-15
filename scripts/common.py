#!/usr/bin/env python3
"""Shared helpers for the constrained portfolio project (standard library + numpy only)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = {"daily": 252, "weekly": 52, "monthly": 12}
TRADING_DAYS = 252


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_config(cfg: dict) -> list[str]:
    """Return a list of human-readable configuration problems (empty = valid)."""
    problems: list[str] = []
    tickers = cfg.get("tickers", [])
    n = len(tickers)
    if n < 2:
        problems.append("need at least 2 tickers")
    if len(set(tickers)) != n:
        problems.append("duplicate tickers in config")
    c = cfg.get("constraints", {})
    lo, hi, tv = c.get("min_weight"), c.get("max_weight"), c.get("target_volatility")
    if lo is None or hi is None:
        problems.append("min_weight and max_weight are required")
    else:
        if not (0 <= lo <= hi <= 1):
            problems.append(f"require 0 <= min_weight <= max_weight <= 1 (got {lo}, {hi})")
        if n and lo * n > 1 + 1e-12:
            problems.append(f"min_weight * n_assets = {lo * n:.3f} > 1: no feasible weights")
        if n and hi * n < 1 - 1e-12:
            problems.append(f"max_weight * n_assets = {hi * n:.3f} < 1: no feasible weights")
    if tv is not None and not (0 < tv <= 2):
        problems.append(f"target_volatility out of range (got {tv})")
    if cfg.get("return_frequency", "monthly") not in PERIODS_PER_YEAR:
        problems.append("return_frequency must be daily, weekly or monthly")
    rf = cfg.get("risk_free_rate", 0.0)
    if not (-0.05 <= rf <= 0.25):
        problems.append(f"risk_free_rate looks implausible (got {rf})")
    return problems


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """prices: wide DataFrame (rows=dates, cols=tickers) -> simple returns."""
    return prices.pct_change(fill_method=None).dropna(how="any")


def ann_return_daily(returns: pd.DataFrame, weights: np.ndarray) -> float:
    """Geometric annualised return of a daily-rebalanced portfolio (CAGR)."""
    port = returns.to_numpy() @ np.asarray(weights, dtype=float)
    growth = float(np.prod(1.0 + port)) ** (TRADING_DAYS / len(port)) - 1.0
    return growth


def ann_vol_daily(returns: pd.DataFrame, weights: np.ndarray, periods: int | None = None) -> float:
    port = returns.to_numpy() @ np.asarray(weights, dtype=float)
    n = periods if periods is not None else TRADING_DAYS
    return float(np.std(port, ddof=1) * np.sqrt(n))


def period_returns(returns: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample simple daily returns to the configured frequency.

    monthly -> calendar month-end, compounded; weekly -> W-FRI, compounded; daily -> unchanged.
    """
    if freq == "daily":
        return returns
    if freq == "monthly":
        return (1.0 + returns).resample("ME").prod() - 1.0
    if freq == "weekly":
        return (1.0 + returns).resample("W-FRI").prod() - 1.0
    raise ValueError(f"unknown frequency {freq}")


def monthly_ann_vol(returns: pd.DataFrame, weights: np.ndarray) -> float:
    """Volatility annualised from monthly returns (12 periods per year)."""
    port = returns.to_numpy() @ np.asarray(weights, dtype=float)
    return float(np.std(port, ddof=1) * np.sqrt(PERIODS_PER_YEAR["monthly"]))


def sharpe_from_returns(returns: pd.DataFrame, weights: np.ndarray, rf: float, freq: str = "monthly") -> float:
    """Sharpe = (annualised arithmetic mean return - rf) / annualised volatility.

    Uses the same convention for every portfolio: period returns -> mean * periods_per_year,
    volatility = std(ddof=1) * sqrt(periods_per_year).
    """
    port = returns.to_numpy() @ np.asarray(weights, dtype=float)
    n = PERIODS_PER_YEAR[freq]
    mu = float(np.mean(port) * n)
    vol = float(np.std(port, ddof=1) * np.sqrt(n))
    if vol <= 0:
        return float("nan")
    return (mu - rf) / vol
