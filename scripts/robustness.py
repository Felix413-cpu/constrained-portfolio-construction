#!/usr/bin/env python3
"""Robustness: in-sample vs out-of-sample, costs, sensitivity, and two comparison cases (max-Sharpe / min-variance)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from optimize import solve_max_sharpe, stats_daily
from common import PERIODS_PER_YEAR, load_config, period_returns, to_returns

TRADING_DAYS = 252


def min_variance(sigma_m, lo, hi, freq="monthly"):
    n = len(sigma_m)
    k = PERIODS_PER_YEAR[freq]
    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}]
    best = None
    rng = np.random.default_rng(3)
    for _ in range(40):
        w0 = np.clip(rng.dirichlet(np.ones(n)), lo, hi)
        w0 = w0 / w0.sum()
        res = minimize(lambda w: float(w @ sigma_m @ w), w0, method="SLSQP", bounds=[(lo, hi)] * n,
                       constraints=cons, options={"maxiter": 500, "ftol": 1e-14})
        if res.success and res.x is not None:
            w = np.clip(res.x, lo, hi)
            w = w / w.sum()
            v = float(w @ sigma_m @ w)
            if best is None or v < best[0]:
                best = (v, w)
    return None if best is None else best[1]


def metrics_from_returns(returns: pd.DataFrame, weights: np.ndarray, freq="monthly") -> dict:
    """Portfolio statistics on a given segment of returns (monthly rebalancing, same conventions)."""
    m = period_returns(returns, freq).dropna(how="any")
    if len(m) < 2:
        return {"ann_return": float("nan"), "ann_vol": float("nan"), "sharpe": float("nan")}
    w = np.asarray(weights, float)
    port = m.to_numpy() @ w
    k = PERIODS_PER_YEAR[freq]
    ann_vol = float(np.std(port, ddof=1) * np.sqrt(k))
    ann_ret = float((1 + port).prod() ** (k / len(port)) - 1)
    return {"ann_return": ann_ret, "ann_vol": ann_vol, "sharpe": float((np.mean(port) * k - 0.04) / ann_vol)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--split", default="2024-01-01", help="out-of-sample start")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tickers = cfg["tickers"]
    lo, hi = cfg["constraints"]["min_weight"], cfg["constraints"]["max_weight"]
    rf = cfg["risk_free_rate"]
    freq = cfg.get("return_frequency", "monthly")

    prices = pd.read_csv(args.prices, parse_dates=["date"], index_col="date").sort_index()[tickers]
    daily = to_returns(prices)
    split = pd.Timestamp(args.split)

    # ---- 1. in-sample (2022-2023) vs out-of-sample (2024-2025) ----
    ins = daily[daily.index < split]
    oos = daily[daily.index >= split]
    def stats_in(ree):
        m = period_returns(ree, freq).dropna(how="any")
        mu, S = m.mean().to_numpy(), m.cov().to_numpy()
        return mu, S, m
    mu_i, S_i, m_i = stats_in(ins)
    solved = solve_max_sharpe(mu_i, S_i, lo, hi, rf, freq)
    w_is = solved[0]
    w_eq = np.full(len(tickers), 1.0 / len(tickers))
    w_mv = min_variance(S_i, lo, hi, freq)
    rows = []
    for name, w in [("max-sharpe (in-sample fit)", w_is), ("equal-weight", w_eq), ("min-variance (in-sample fit)", w_mv)]:
        a = metrics_from_returns(ins, w, freq)
        b = metrics_from_returns(oos, w, freq)
        rows.append({"strategy": name, "is_ann_return": a["ann_return"], "is_ann_vol": a["ann_vol"], "is_sharpe": a["sharpe"],
                     "oos_ann_return": b["ann_return"], "oos_ann_vol": b["ann_vol"], "oos_sharpe": b["sharpe"]})
    oos_table = pd.DataFrame(rows)
    oos_table.to_csv(out / "oos_comparison.csv", index=False, float_format="%.6f")

    # ---- 2. sensitivity: risk-free rate, min weight, max weight ----
    m_full = period_returns(daily, freq).dropna(how="any")
    mu_f, S_f = m_full.mean().to_numpy(), m_full.cov().to_numpy()
    sens = []
    for rf_try in [0.02, 0.03, 0.04, 0.05]:
        s = solve_max_sharpe(mu_f, S_f, lo, hi, rf_try, freq)
        if s is not None:
            st = stats_daily(daily, s[0], rf_try, freq)
            sens.append({"parameter": "risk_free_rate", "value": rf_try, "sharpe": st["sharpe"], "ann_vol": st["ann_vol"],
                         "weights": {t: round(float(x), 4) for t, x in zip(tickers, s[0])}})
    for lo_try in [0.02, 0.05, 0.10]:
        s = solve_max_sharpe(mu_f, S_f, lo_try, hi, rf, freq)
        if s is not None:
            st = stats_daily(daily, s[0], rf, freq)
            sens.append({"parameter": "min_weight", "value": lo_try, "sharpe": st["sharpe"], "ann_vol": st["ann_vol"],
                         "weights": {t: round(float(x), 4) for t, x in zip(tickers, s[0])}})
    for hi_try in [0.20, 0.30, 0.40, 0.50]:
        s = solve_max_sharpe(mu_f, S_f, lo, hi_try, rf, freq)
        if s is not None:
            st = stats_daily(daily, s[0], rf, freq)
            sens.append({"parameter": "max_weight", "value": hi_try, "sharpe": st["sharpe"], "ann_vol": st["ann_vol"],
                         "weights": {t: round(float(x), 4) for t, x in zip(tickers, s[0])}})
    sens_df = pd.DataFrame([{k: v for k, v in r.items() if k != "weights"} for r in sens])
    sens_df.to_csv(out / "sensitivity.csv", index=False, float_format="%.6f")
    (out / "sensitivity_full.json").write_text(json.dumps(sens, indent=2))

    # ---- 3. transaction-cost drag of moving from equal-weight to the optimised weights ----
    W = pd.read_csv(Path(args.prices).parent / "weights.csv", index_col=0).iloc[:, 0].reindex(tickers).to_numpy()
    turnover = float(np.abs(W - w_eq).sum() / 2.0)  # one-way turnover
    rows_cost = []
    for c in [5, 10, 20]:
        drag = turnover * c / 1e4
        gross = stats_daily(daily, W, rf, freq)
        rows_cost.append({"one_way_cost_bps": c, "one_way_turnover": turnover, "drag_on_initial_wealth": drag,
                          "gross_cagr": gross["ann_return"], "net_cagr_year1": (1 + gross["ann_return"]) * (1 - drag) - 1})
    pd.DataFrame(rows_cost).to_csv(out / "cost_sensitivity.csv", index=False, float_format="%.6f")

    # ---- 4. method comparison on the same sample: max-Sharpe vs min-variance vs equal-weight ----
    w_mv_full = min_variance(S_f, lo, hi, freq)
    w_ms_full = solve_max_sharpe(mu_f, S_f, lo, hi, rf, freq)[0]
    comp = []
    for name, w in [("max-sharpe (primary)", w_ms_full), ("min-variance", w_mv_full), ("equal-weight", w_eq)]:
        st = stats_daily(daily, w, rf, freq)
        comp.append({"method": name, **{k: round(float(v), 4) for k, v in st.items()},
                     "weights": {t: round(float(x), 4) for t, x in zip(tickers, w)}})
    (out / "method_comparison.json").write_text(json.dumps(comp, indent=2))

    print("== out-of-sample comparison (fit 2022-2023, test 2024-2025) ==")
    print(oos_table.round(4).to_string(index=False))
    print("\n== sensitivity ==")
    print(sens_df.round(4).to_string(index=False))
    print("\n== method comparison (full sample) ==")
    for r in comp:
        print(f"  {r['method']:<24} ret={r['ann_return']:.4f} vol={r['ann_vol']:.4f} sharpe={r['sharpe']:.4f} maxw={max(r['weights'].values()):.4f}")
    print(f"\n== turnover vs equal-weight: {turnover:.4f} (one-way), cost drag rows: ==")
    for r in rows_cost:
        print("  ", r)


if __name__ == "__main__":
    main()
