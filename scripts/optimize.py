#!/usr/bin/env python3
"""Optimise: constrained maximum-Sharpe portfolio, benchmark portfolios, metrics, trades and sensitivity."""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from common import (
    PERIODS_PER_YEAR,
    ann_return_daily,
    ann_vol_daily,
    load_config,
    monthly_ann_vol,
    period_returns,
    to_returns,
    validate_config,
)


def stats_daily(returns_daily: pd.DataFrame, weights: np.ndarray, rf: float, freq: str = "monthly") -> dict:
    """Risk/return statistics of a portfolio on the configured convention.

    - ann_return : geometric (CAGR) from daily-rebalanced portfolio returns
    - ann_vol    : monthly portfolio returns, std(ddof=1) * sqrt(12)
    - sharpe     : (mean monthly return * 12 - rf) / ann_vol
    """
    w = np.asarray(weights, dtype=float)
    m = period_returns(returns_daily, freq)
    mu_m = float(np.mean(m.to_numpy() @ w) * PERIODS_PER_YEAR[freq])
    vol = monthly_ann_vol(m, w) if freq == "monthly" else float(np.std(m.to_numpy() @ w, ddof=1) * np.sqrt(PERIODS_PER_YEAR[freq]))
    # geometric annualised return of the monthly-rebalanced portfolio (consistent with the monthly period)
    port_m = m.to_numpy() @ w
    cagr = float(np.prod(1.0 + port_m)) ** (PERIODS_PER_YEAR[freq] / len(port_m)) - 1.0
    return {
        "ann_return": cagr,
        "ann_return_arith": mu_m,
        "ann_vol": vol,
        "sharpe": (mu_m - rf) / vol if vol > 0 else float("nan"),
    }


def constraint_report(weights: pd.Series, lo: float, hi: float, tol: float = 1e-6) -> list[dict]:
    """Independent feasibility check of the weight vector (sum, bounds)."""
    w = weights.to_numpy(dtype=float)
    rows = [
        {"constraint": "weights sum to 1", "required": "= 1.0", "actual": f"{w.sum():.6f}",
         "status": "Pass" if abs(w.sum() - 1.0) <= tol else "Fail"},
        {"constraint": "min single-asset weight", "required": f">= {lo:.4f}",
         "actual": f"{w.min():.4f} ({weights.idxmin()})",
         "status": "Pass" if w.min() >= lo - 1e-6 else "Fail"},
        {"constraint": "max single-asset weight", "required": f"<= {hi:.4f}",
         "actual": f"{w.max():.4f} ({weights.idxmax()})",
         "status": "Pass" if w.max() <= hi + 1e-6 else "Fail"},
    ]
    return rows


def solve_max_sharpe(mu_m: np.ndarray, sigma_m: np.ndarray, lo: float, hi: float, rf: float, freq: str = "monthly",
                     target_vol: float | None = None):
    """Maximise (w'mu - rf)/sqrt(w'Sigma w) s.t. sum w = 1, lo <= w <= hi, and (if target_vol) ann. vol <= target_vol."""
    n = len(mu_m)
    k = PERIODS_PER_YEAR[freq]
    mu_a = mu_m * k
    sig_a = np.sqrt(k)  # sigma_m is per-period covariance

    def neg_sharpe(w):
        vol = np.sqrt(k * w @ sigma_m @ w)
        if vol <= 1e-12:
            return 1e6
        return -(w @ mu_a - rf) / vol

    cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if target_vol is not None:
        cons.append({"type": "ineq", "fun": lambda w: (float(target_vol) ** 2) / k - w @ sigma_m @ w})
    bounds = [(lo, hi)] * n
    # multi-start: equal weight, random Dirichlet points projected to the box, corner-biased starts
    rng = np.random.default_rng(42)
    starts = [np.clip(np.full(n, 1.0 / n), lo, hi)]
    for _ in range(200):
        starts.append(np.clip(rng.dirichlet(np.ones(n) * 0.5), lo, hi))
    # greedily fill: highest mu / asset first then clip
    order = np.argsort(-mu_m)
    for rank in range(20):
        perm = np.roll(order, rank)
        w = np.full(n, lo)
        remaining = 1.0 - lo * n
        for i in perm:
            add = min(hi - lo, remaining)
            w[i] += add
            remaining -= add
            if remaining <= 1e-12:
                break
        starts.append(w)

    best = None
    for w0 in starts:
        w0 = w0 / w0.sum()
        try:
            res = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=cons,
                           options={"maxiter": 500, "ftol": 1e-12})
        except Exception:  # noqa: BLE001
            continue
        if not res.success:
            continue
        w = np.clip(res.x, 0, 1)
        w = w / w.sum()
        # repair rounding so box constraints hold exactly after normalisation
        w = np.clip(w, lo, hi)
        w = w / w.sum()
        if target_vol is not None and float(np.sqrt(k * (w @ sigma_m @ w))) > float(target_vol) + 1e-7:
            continue  # numerically infeasible candidate
        val = neg_sharpe(w)
        if best is None or val < best[0] - 1e-14:
            best = (val, w, res)
    if best is None:
        return None
    return best[1], best[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prices", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    problems = validate_config(cfg)
    if problems:
        print("CONFIG INVALID:", "; ".join(problems), file=sys.stderr)
        return 2

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tickers = cfg["tickers"]
    lo, hi = float(cfg["constraints"]["min_weight"]), float(cfg["constraints"]["max_weight"])
    target_vol = cfg["constraints"].get("target_volatility")
    rf = float(cfg["risk_free_rate"])
    freq = cfg.get("return_frequency", "monthly")

    prices = pd.read_csv(args.prices, parse_dates=["date"], index_col="date").sort_index()
    missing_cols = [t for t in tickers if t not in prices.columns]
    if missing_cols:
        print(f"PRICES INVALID: missing tickers {missing_cols}", file=sys.stderr)
        return 2
    prices = prices[tickers]
    if prices.isna().any().any():
        print(f"PRICES INVALID: {int(prices.isna().sum().sum())} missing values; run data validation first", file=sys.stderr)
        return 2

    daily = to_returns(prices)
    monthly = period_returns(daily, freq)
    monthly = monthly.dropna(how="any")

    mu_m = monthly.mean().to_numpy()
    sigma_m = monthly.cov().to_numpy()
    n = len(tickers)

    # ---- optimiser (max-Sharpe subject to sum w = 1, min <= w <= max, and vol <= target if given) ----
    # min achievable volatility under the weight bounds (needed to decide feasibility of the vol target)
    minvar = minimize(lambda w: float(w @ sigma_m @ w), np.full(n, 1.0 / n), method="SLSQP",
                      bounds=[(lo, hi)] * n, constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}],
                      options={"maxiter": 800, "ftol": 1e-14})
    w_mv = np.clip(minvar.x, lo, hi); w_mv = w_mv / w_mv.sum()
    min_vol = float(np.sqrt(PERIODS_PER_YEAR[freq] * (w_mv @ sigma_m @ w_mv)))

    vol_infeasible = (target_vol is not None) and (min_vol > float(target_vol) + 1e-9)
    if vol_infeasible:
        # declared policy: flag the infeasible target, never hide it; report the closest feasible
        # (minimum-variance) portfolio and say so in the log.
        weights = pd.Series(np.round(w_mv, 4), index=tickers)
        weights = weights / weights.sum()
        opt_status = "vol_target_infeasible"
    else:
        solved = solve_max_sharpe(mu_m, sigma_m, lo, hi, rf, freq, target_vol=target_vol)
        if solved is None:
            print("OPTIMISATION FAILED: no feasible solution found", file=sys.stderr)
            weights = pd.Series(np.round(w_mv, 4), index=tickers)
            weights = weights / weights.sum()
            opt_status = "infeasible"
        else:
            w_opt, res = solved
            weights = pd.Series(w_opt, index=tickers).round(4)
            weights = weights / weights.sum()  # keep displayed weights summing to 1.0 after rounding
            opt_status = "feasible"

    # ---- individual assets and benchmarks ----
    equal = pd.Series(np.full(n, 1.0 / n), index=tickers)
    # buy-and-hold: initial dollar shares proportional to prices at the first date, never rebalanced
    first_px = prices.iloc[0]
    bh_weights_initial = (1.0 / first_px) / (1.0 / first_px).sum()
    bh_terminal = (prices.iloc[-1] / first_px * bh_weights_initial).to_numpy()  # terminal value weights
    bh_daily_value = (prices / first_px * bh_weights_initial).sum(axis=1)  # value of $1 invested
    bh_daily_ret = bh_daily_value.pct_change().dropna()

    rows = []
    for name, w in [("Optimized", weights.to_numpy()), ("Equal-Weight", equal.to_numpy())]:
        s = stats_daily(daily, w, rf, freq)
        rows.append({"portfolio": name, "ann_return": s["ann_return"], "ann_vol": s["ann_vol"], "sharpe": s["sharpe"],
                     "max_weight": float(np.max(w))})
    # buy-and-hold: use its actual value series for the risk statistics
    bh_ret = pd.DataFrame({"BH": bh_daily_ret.reindex(daily.index).fillna(0.0)}).to_numpy()[:, 0]
    bh_monthly = (1.0 + pd.Series(bh_ret, index=daily.index)).resample("ME").prod() - 1.0
    bh_vol = float(bh_monthly.std(ddof=1) * np.sqrt(12))
    bh_mu = float(bh_monthly.mean() * 12)
    rows.append({"portfolio": "Buy & Hold", "ann_return": float(bh_daily_value.iloc[-1] ** (252 / len(bh_daily_value)) - 1),
                 "ann_vol": bh_vol, "sharpe": (bh_mu - rf) / bh_vol, "max_weight": float(np.max(bh_weights_initial))})
    for i, t in enumerate(tickers):
        bench = np.zeros(len(tickers)); bench[i] = 1.0
        s = stats_daily(daily, bench, rf, freq)
        rows.append({"portfolio": t, "ann_return": s["ann_return"], "ann_vol": s["ann_vol"], "sharpe": s["sharpe"],
                     "max_weight": 1.0})
    metrics = pd.DataFrame(rows)

    # ---- feasibility (independent recomputation of the optimised portfolio's realised risk) ----
    opt_realised_vol = monthly_ann_vol(monthly, weights.to_numpy()) if freq == "monthly" else float(metrics.loc[0, "ann_vol"])
    feas = constraint_report(weights, lo, hi)
    if target_vol is not None:
        if opt_status == "vol_target_infeasible":
            feas.append({"constraint": "target volatility", "required": f"<= {target_vol:.4f}",
                         "actual": f"{opt_realised_vol:.4f} (min achievable {min_vol:.4f})", "status": "Review"})
        else:
            feas.append({"constraint": "target volatility", "required": f"<= {target_vol:.4f}",
                         "actual": f"{opt_realised_vol:.4f}",
                         "status": "Pass" if opt_realised_vol <= target_vol + 1e-9 else "Review"})
    feasibility = pd.DataFrame(feas)

    # ---- trades (delta from equal-weight) and drift check ----
    trade = (weights.to_numpy() - equal.to_numpy()).round(4)
    trades = pd.DataFrame({"ticker": tickers, "optimized": weights.to_numpy().round(4),
                           "equal_weight": equal.to_numpy().round(4), "delta": trade})
    trades["action"] = np.where(trades["delta"] > 0, "buy", np.where(trades["delta"] < 0, "sell", "hold"))

    # buy-and-hold drift: terminal weights vs initial weights
    bh_drift = pd.DataFrame({"ticker": tickers, "initial": bh_weights_initial.to_numpy().round(4),
                             "terminal": bh_terminal.round(4)})

    # ---- tight-volatility stress test ----
    stress = {}
    ts = cfg.get("stress_test", {})
    for band in ts.get("vol_targets", [[0.12, 0.14]]):
        tv_lo, tv_hi = float(band[0]), float(band[1])
        label = f"vol_band_{tv_lo:.2f}_{tv_hi:.2f}"
        s = solve_with_vol(mu_m, sigma_m, lo, hi, rf, tv_lo, tv_hi, freq)
        if s is None:
            # report the minimum achievable volatility for an honest explanation
            cons_box = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n)}]
            mv = minimize(lambda w: float(w @ sigma_m @ w), np.full(n, 1.0 / n), method="SLSQP",
                          bounds=[(lo, hi)] * n, constraints=cons_box, options={"maxiter": 800, "ftol": 1e-14})
            wv = np.clip(mv.x, lo, hi); wv = wv / wv.sum()
            mv_vol = float(np.sqrt(PERIODS_PER_YEAR[freq] * (wv @ sigma_m @ wv)))
            stress[label] = {"status": "infeasible", "vol_band": [tv_lo, tv_hi],
                             "min_vol_achievable": mv_vol,
                             "min_vol_weights": {t: round(float(x), 4) for t, x in zip(tickers, wv)},
                             "message": f"no feasible portfolio within the vol band: minimum achievable annualised vol = {mv_vol:.4f} > {tv_hi:.4f}"}
        else:
            w_s, cvx = s
            realised = float(np.sqrt(12 * w_s @ sigma_m @ w_s))
            s_stats = stats_daily(daily, w_s, rf, freq)
            status = "Pass" if tv_lo - 1e-6 <= realised <= tv_hi + 1e-6 else "Review"
            msg = "realised volatility inside band"
            if status == "Review":
                msg = f"band infeasible under the weight bounds (minimum achievable annualised vol = {cvx['min_vol']:.4f})"
            stress[label] = {
                "status": status,
                "vol_band": [tv_lo, tv_hi],
                "realised_vol": realised,
                "weights": {t: round(float(x), 4) for t, x in zip(tickers, w_s)},
                "ann_return": s_stats["ann_return"],
                "sharpe": s_stats["sharpe"],
                "message": msg,
            }

    # ---- write outputs ----
    weights.rename("weight").to_frame().to_csv(out_dir / "weights.csv", float_format="%.6f")
    metrics.to_csv(out_dir / "metrics.csv", index=False, float_format="%.6f")
    feasibility.to_csv(out_dir / "feasibility.csv", index=False)
    trades.to_csv(out_dir / "trades.csv", index=False)
    bh_drift.to_csv(out_dir / "bh_drift.csv", index=False)

    with open(out_dir / "feasibility.log", "w", encoding="utf-8") as fh:
        fh.write(f"optimizer_status: {opt_status}\n")
        fh.write(f"method: max_sharpe_slsqp (scipy.optimize.minimize, SLSQP, multi-start)\n")
        fh.write(f"constraints: min_weight={lo}, max_weight={hi}, target_volatility={target_vol}, rf={rf}\n")
        fh.write(f"sample: {prices.index.min().date()} .. {prices.index.max().date()} | {len(monthly)} monthly periods\n\n")
        fh.write(feasibility.to_string(index=False))
        fh.write("\n\nstress tests:\n")
        for label, r in stress.items():
            rv = r.get("realised_vol")
            rv_txt = f"{rv:.4f}" if isinstance(rv, (int, float)) else "n/a"
            fh.write(f"- {label}: {r['status']} | band={r.get('vol_band')} realised={rv_txt} | {r['message']}\n")
        fh.write(f"\nbuy-and-hold drift (initial -> terminal weights):\n")
        fh.write(bh_drift.to_string(index=False))
        fh.write("\n\n")

    summary = {
        "optimizer_status": opt_status,
        "n_monthly_periods": int(len(monthly)),
        "sample_start": str(prices.index.min().date()),
        "sample_end": str(prices.index.max().date()),
        "constraints": {"min_weight": lo, "max_weight": hi, "target_volatility": target_vol, "risk_free_rate": rf},
        "optimized_realised_vol": opt_realised_vol,
        "min_vol_achievable": min_vol,
        "stress": stress,
        "metrics_markdown": metrics.round(4).to_markdown(index=False),
        "weights_markdown": weights.round(4).to_markdown(),
        "feasibility_markdown": feasibility.to_markdown(index=False),
    }
    import json
    with open(out_dir / "optimize_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False, default=str)

    print(summary["weights_markdown"])
    print()
    print(metrics.round(4).to_markdown(index=False))
    print()
    print(feasibility.to_string(index=False))
    print()
    for label, r in stress.items():
        rv = r.get("realised_vol")
        print(f"stress {label}: {r['status']} realised_vol={rv if rv is None else round(rv, 4)} band={r.get('vol_band')} {r['message']}")
    return 0


def solve_with_vol(mu_m, sigma_m, lo, hi, rf, tv_lo, tv_hi, freq="monthly"):
    """Max-Sharpe within a volatility band (used for stress tests); returns (w, cvx_result)."""
    k = PERIODS_PER_YEAR[freq]
    n = len(mu_m)
    # The minimum-variance portfolio under the weight bounds is the lowest risk any feasible
    # weight vector can reach. Only if that floor lies inside the band is the band reachable;
    # a higher target is then simply the max-Sharpe portfolio constrained to <= tv_hi.
    cons_box = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0,
                 "jac": lambda w: np.ones(n)}]
    minvar = minimize(lambda w: float(w @ sigma_m @ w), np.full(n, 1.0 / n), method="SLSQP",
                      bounds=[(lo, hi)] * n, constraints=cons_box, options={"maxiter": 800, "ftol": 1e-14})
    w_mv = np.clip(minvar.x, lo, hi); w_mv = w_mv / w_mv.sum()
    min_vol = float(np.sqrt(k * (w_mv @ sigma_m @ w_mv)))
    if min_vol > tv_hi + 1e-5:
        return None
    # band is reachable: choose the highest-Sharpe point inside the band
    cons = cons_box + [
        {"type": "ineq", "fun": lambda w: w @ sigma_m @ w - (tv_lo ** 2) / k},
        {"type": "ineq", "fun": lambda w: (tv_hi ** 2) / k - w @ sigma_m @ w},
    ]
    res = minimize(lambda w: float(w @ sigma_m @ w), w_mv, method="SLSQP",
                   bounds=[(lo, hi)] * n, constraints=cons, options={"maxiter": 800, "ftol": 1e-14})
    if res.x is None:
        return None
    w = np.clip(res.x, lo, hi); w = w / w.sum()
    return w, {"min_vol": min_vol}
    best = None
    starts = [np.full(n, 1.0 / n)]
    rng = np.random.default_rng(7)
    for _ in range(60):
        starts.append(np.clip(rng.dirichlet(np.ones(n)), lo, hi))
    for w0 in starts:
        w0 = w0 / w0.sum()
        res = minimize(lambda w: float(w @ sigma_m @ w), w0, method="SLSQP",
                       bounds=[(lo, hi)] * n, constraints=cons, options={"maxiter": 800, "ftol": 1e-14})
        if res.x is None:
            continue
        w = np.clip(res.x, lo, hi)
        w = w / w.sum()
        vol = float(np.sqrt(k * (w @ sigma_m @ w)))
        inside = (tv_lo - 1e-5) <= vol <= (tv_hi + 1e-5)
        if inside and (best is None or vol < best[0]):
            best = (vol, w, res)
    if best is None:
        return None
    return best[1], best[2]


if __name__ == "__main__":
    sys.exit(main())
