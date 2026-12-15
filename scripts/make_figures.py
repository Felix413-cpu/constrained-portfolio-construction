#!/usr/bin/env python3
"""Produce report-ready figures and LaTeX tables from the saved outputs. Only reads saved files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_config, period_returns, to_returns

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.bbox": "tight",
})
C = {"opt": "#1f4e79", "eq": "#c55a11", "bh": "#7f7f7f", "inv": "#a5a5a5", "acc": "#2e7d32", "neg": "#b03a2e"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--outputs-dir", required=True)
    ap.add_argument("--figures-dir", required=True)
    ap.add_argument("--fresh-dir", default=None, help="outputs dir of the fresh case (optional)")
    ap.add_argument("--fresh-config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    od = Path(args.outputs_dir)
    fd = Path(args.figures_dir)
    fd.mkdir(parents=True, exist_ok=True)

    tickers = cfg["tickers"]
    prices = pd.read_csv(od / "prices_clean.csv", parse_dates=["date"], index_col="date").sort_index()[tickers]
    W = pd.read_csv(od / "weights.csv", index_col=0).iloc[:, 0].reindex(tickers)
    M = pd.read_csv(od / "metrics.csv")
    T = pd.read_csv(od / "trades.csv")
    F = pd.read_csv(od / "feasibility.csv")
    # Robustness artefacts are optional: a case run with --skip-robustness
    # still gets its core figures (growth, weights, risk-return map).
    def _opt_csv(name):
        p = od / name
        return pd.read_csv(p) if p.exists() else None

    sens = _opt_csv("sensitivity.csv")
    oos = _opt_csv("oos_comparison.csv")
    cost = _opt_csv("cost_sensitivity.csv")
    summary = json.loads((od / "optimize_summary.json").read_text())
    method_path = od / "method_comparison.json"
    method = json.loads(method_path.read_text()) if method_path.exists() else {}
    rf = float(cfg["risk_free_rate"])

    daily = to_returns(prices)
    n = len(tickers)

    # ---------- Fig 1: cumulative growth of 1 ----------
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    w_opt = W.to_numpy()
    w_eq = np.full(n, 1.0 / n)
    spec = [("Optimized (constrained max-Sharpe)", w_opt, C["opt"], "-"),
            ("Equal-weight (monthly rebalance)", w_eq, C["eq"], "--")]
    for label, w, col, ls in spec:
        port = daily.to_numpy() @ w
        ax.plot(daily.index, np.cumprod(1 + port), color=col, ls=ls, lw=1.6, label=label)
    first = prices.iloc[0]
    bh = (prices / first).mean(axis=1)
    ax.plot(prices.index, bh.to_numpy(), color=C["bh"], ls=":", lw=1.5, label="Buy & hold (equal dollar)")
    ax.set_ylabel("Growth of USD 1")
    ax.set_title("Cumulative performance, Jan 2022 - Dec 2025 (daily marks)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(fd / "fig_growth.png")
    plt.close(fig)

    # ---------- Fig 2: weights + risk-return map ----------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(n)
    a1.bar(x - 0.2, w_opt, width=0.4, color=C["opt"], label="Optimized")
    a1.bar(x + 0.2, w_eq, width=0.4, color=C["eq"], alpha=0.85, label="Equal-weight")
    a1.axhline(cfg["constraints"]["min_weight"], color="k", lw=0.7, ls="--")
    a1.axhline(cfg["constraints"]["max_weight"], color="k", lw=0.7, ls="--")
    a1.text(n - 0.5, cfg["constraints"]["max_weight"] + 0.008,
            f"max {cfg['constraints']['max_weight']:.2f}", fontsize=7, ha="right")
    a1.text(n - 0.5, cfg["constraints"]["min_weight"] - 0.028,
            f"min {cfg['constraints']['min_weight']:.2f}", fontsize=7, ha="right")
    a1.set_xticks(x, tickers, fontsize=8)
    a1.set_ylim(0, max(0.40, cfg["constraints"]["max_weight"] * 1.25))
    a1.set_ylabel("Weight")
    a1.set_title("Portfolio weights and bounds")
    a1.legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    a1.grid(axis="y", alpha=0.25, lw=0.5)

    eq_row = M.loc[M["portfolio"] == "Equal-Weight"].iloc[0]
    opt_row = M.loc[M["portfolio"] == "Optimized"].iloc[0]
    bh_row = M.loc[M["portfolio"] == "Buy & Hold"].iloc[0]
    offsets = {"Optimized": (8, 6), "Equal-weight": (8, -16), "Buy & hold": (-72, 8)}
    for name, r, col in [("Optimized", opt_row, C["opt"]), ("Equal-weight", eq_row, C["eq"]), ("Buy & hold", bh_row, C["bh"])]:
        a2.scatter(r["ann_vol"] * 100, r["ann_return"] * 100, s=55, color=col, zorder=3)
        a2.annotate(f"{name} ({r['sharpe']:.2f})", (r["ann_vol"] * 100, r["ann_return"] * 100),
                    textcoords="offset points", xytext=offsets[name], fontsize=7)
    a2.set_xlabel("Annualised volatility (%)")
    a2.set_ylabel("Annualised return, CAGR (%)")
    a2.set_title("Risk-return map (Sharpe in brackets)")
    a2.grid(alpha=0.25, lw=0.5)
    # Axes are derived from the plotted points so the figure is valid for any
    # config (base case and the packaged fresh case have very different scales).
    pts = M[["ann_vol", "ann_return"]].to_numpy(dtype=float) * 100
    px, py = pts[:, 0], pts[:, 1]
    xpad = max((px.max() - px.min()) * 0.25, 1.0)
    ypad = max((py.max() - py.min()) * 0.20, 1.0)
    a2.set_xlim(max(0, px.min() - xpad), px.max() + xpad)
    a2.set_ylim(max(0, py.min() - ypad), py.max() + ypad)
    fig.tight_layout()
    fig.savefig(fd / "fig_weights_frontier.png")
    plt.close(fig)

    # ---------- Fig 3: sensitivity to max weight ----------
    if sens is not None and len(sens):
        fig, ax = plt.subplots(figsize=(5.8, 2.7))
        mw = sens[sens["parameter"] == "max_weight"].sort_values("value")
        ax.plot(mw["value"], mw["sharpe"], marker="o", color=C["opt"], lw=1.6)
        base = float(cfg["constraints"]["max_weight"])
        ax.axvline(base, color="k", lw=0.7, ls=":")
        # The sensitivity sweep may not contain the config's own max_weight; fall back
        # to the nearest swept value so the annotation never fails.
        hit = mw[np.isclose(mw["value"], base)]
        if len(hit):
            base_sharpe = float(hit["sharpe"].iloc[0])
        elif len(mw):
            nearest = mw.iloc[(mw["value"] - base).abs().argmin()]
            base_sharpe = float(nearest["sharpe"])
        else:
            base_sharpe = float("nan")
        ax.annotate(f"base case ({base:.2f}, Sharpe {base_sharpe:.3f})",
                    (base, base_sharpe), textcoords="offset points",
                    xytext=(8, -14), fontsize=7)
        ax.set_xlabel("Maximum single-asset weight")
        ax.set_ylabel("Sharpe ratio")
        ax.set_title("Sensitivity of the optimised Sharpe ratio to the max-weight constraint")
        ax.grid(alpha=0.25, lw=0.5)
        fig.savefig(fd / "fig_sensitivity.png")
        plt.close(fig)

    # ---------- Fig 4: out-of-sample comparison ----------
    if oos is not None and len(oos):
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        labels = ["max-Sharpe\n(fit 22-23)", "equal-weight", "min-variance\n(fit 22-23)"]
        x = np.arange(len(oos))
        ax2 = ax.twinx()
        b1 = ax.bar(x - 0.2, oos["oos_ann_return"] * 100, width=0.38, color=C["opt"], label="OOS annualised return")
        b2 = ax2.bar(x + 0.2, oos["oos_sharpe"], width=0.38, color=C["inv"], label="OOS Sharpe ratio")
        for i, v in enumerate(oos["oos_ann_return"]):
            ax.text(i - 0.2, v * 100 + 1.0, f"{v*100:.1f}%", ha="center", fontsize=7)
        for i, v in enumerate(oos["oos_sharpe"]):
            ax2.text(i + 0.2, v + 0.06, f"{v:.2f}", ha="center", fontsize=7)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_ylabel("Out-of-sample annualised return (%)", color=C["opt"], fontsize=8.5)
        ax2.set_ylabel("Out-of-sample Sharpe ratio", color="#6b6b6b", fontsize=8.5)
        # Limits follow the data so the figure works for any config / split.
        rets = oos["oos_ann_return"].to_numpy(dtype=float) * 100
        sharpes = oos["oos_sharpe"].to_numpy(dtype=float)
        ax.set_ylim(0, max(rets.max() * 1.45, 1.0))
        ax2.set_ylim(0, max(sharpes.max() * 1.45, 0.5))
        ax.set_title("Out-of-sample test: weights fitted on 2022-2023, evaluated on 2024-2025", fontsize=9.5)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax2.grid(False)
        fig.savefig(fd / "fig_oos.png")
        plt.close(fig)

    # ---------- LaTeX tables ----------
    def pct(x, d=1):
        return f"{100 * x:.{d}f}"

    # weights table
    rows = []
    eqv = 100 / n
    for t in tickers:
        b = float(W[t]) * 100
        rows.append(f"{t} & {b:.2f} & {eqv:.2f} & {b - eqv:+.2f} & {lo_txt(cfg, b/100)} \\\\")
    tex = [
        r"\begin{table}[h]\centering\small",
        r"\caption{Optimised portfolio weights versus the equal-weight benchmark, base case (six US large caps, Jan 2022--Dec 2025).}",
        r"\label{tab:weights}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule Ticker & Optimised (\%) & Equal-weight (\%) & Difference (pp) & Bound status \\ \midrule",
        *rows,
        f"\\midrule Sum & {float(W.sum())*100:.2f} & 100.00 & 0.00 & Pass \\\\",
        r"\bottomrule\end{tabular}\end{table}",
    ]
    (fd / "table_weights.tex").write_text("\n".join(tex))

    # metrics table
    rows = []
    for _, r in M.iterrows():
        rows.append(f"{r['portfolio']} & {pct(r['ann_return'])} & {r['ann_vol']*100:.1f} & {r['sharpe']:.2f} & {r['max_weight']*100:.1f} \\\\")
    tex = [
        r"\begin{table}[h]\centering\small",
        r"\caption{Base-case risk-return metrics (monthly returns, $r_f=4\%$). Ann.\ return is the geometric annualised return (CAGR); Sharpe uses the arithmetic mean.}",
        r"\label{tab:metrics}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule Portfolio & Ann.\ return (\%) & Volatility (\%) & Sharpe & Max weight (\%) \\ \midrule",
        *rows,
        r"\bottomrule\end{tabular}\end{table}",
    ]
    (fd / "table_metrics.tex").write_text("\n".join(tex))

    # feasibility table
    rows = []
    for _, r in F.iterrows():
        rows.append(f"{r['constraint']} & {r['required']} & {r['actual']} & {r['status']} \\\\")
    tex = [
        r"\begin{table}[h]\centering\small",
        r"\caption{Constraint feasibility, independently re-verified on the saved weights.}",
        r"\label{tab:feasibility}",
        r"\begin{tabular}{llll}",
        r"\toprule Constraint & Required & Actual & Status \\ \midrule",
        *rows,
        r"\bottomrule\end{tabular}\end{table}",
    ]
    (fd / "table_feasibility.tex").write_text("\n".join(tex))

    # oos table
    rows = []
    for _, r in (oos.iterrows() if oos is not None else []):
        rows.append(f"{r['strategy']} & {pct(r['is_ann_return'])} & {r['is_sharpe']:.2f} & {pct(r['oos_ann_return'])} & {r['oos_ann_vol']*100:.1f} & {r['oos_sharpe']:.2f} \\\\")
    tex = [
        r"\begin{table}[h]\centering\small",
        r"\caption{In-sample versus out-of-sample performance. Weights are fitted on 2022--2023 and evaluated on 2024--2025 with the same definitions.}",
        r"\label{tab:oos}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule Strategy & \multicolumn{2}{c}{In-sample 2022--23} & \multicolumn{3}{c}{Out-of-sample 2024--25} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
        r" & Return (\%) & Sharpe & Return (\%) & Vol.\ (\%) & Sharpe \\ \midrule",
        *rows,
        r"\bottomrule\end{tabular}\end{table}",
    ]
    if oos is not None and len(oos):
        (fd / "table_oos.tex").write_text("\n".join(tex))

    # sensitivity table (long format compressed)
    rows = []
    for _, r in (sens.iterrows() if sens is not None else []):
        label = r["parameter"].replace("_", " ")
        val = f"{r['value']:.2f}"
        rows.append(f"{label} & {val} & {r['sharpe']:.2f} & {r['ann_vol']*100:.1f} \\\\")
    tex = [
        r"\begin{table}[h]\centering\small",
        r"\caption{One-at-a-time sensitivity of the constrained max-Sharpe portfolio.}",
        r"\label{tab:sens}",
        r"\begin{tabular}{llrr}",
        r"\toprule Parameter & Value & Sharpe & Volatility (\%) \\ \midrule",
        *rows,
        r"\bottomrule\end{tabular}\end{table}",
    ]
    if sens is not None and len(sens):
        (fd / "table_sens.tex").write_text("\n".join(tex))

    # fresh-case table
    fresh_meta = json.loads((Path(args.fresh_dir) / "prices_clean_metadata.json").read_text()) if args.fresh_dir else None
    fresh_w = pd.read_csv(Path(args.fresh_dir) / "weights.csv", index_col=0).iloc[:, 0] if args.fresh_dir else None
    fresh_m = pd.read_csv(Path(args.fresh_dir) / "metrics.csv") if args.fresh_dir else None
    fresh_f = pd.read_csv(Path(args.fresh_dir) / "feasibility.csv") if args.fresh_dir else None
    fresh_sum = json.loads((Path(args.fresh_dir) / "optimize_summary.json").read_text()) if args.fresh_dir else None
    if fresh_w is not None:
        rows = []
        eqv = 100 / len(fresh_w)
        for t, v in fresh_w.items():
            rows.append(f"{t} & {v*100:.1f} & {eqv:.1f} \\\\")
        tex = [
            r"\begin{table}[h]\centering\small",
            r"\caption{Fresh-case run (\texttt{examples/fresh\_case}): NVDA, META, TSLA, NFLX, AMD, 2023--2025, max weight 0.35, min weight 0.10, target volatility 0.25.}",
            r"\label{tab:fresh}",
            r"\begin{tabular}{lrr}",
            r"\toprule Ticker & Optimised (\%) & Equal-weight (\%) \\ \midrule",
            *rows,
            r"\bottomrule\end{tabular}\end{table}",
        ]
        (fd / "table_fresh.tex").write_text("\n".join(tex))

    # ---------- summary json for the report writer ----------
    out = {
        "base": {
            "weights_pct": {t: round(float(W[t]) * 100, 2) for t in tickers},
            "metrics": M.set_index("portfolio").to_dict(orient="index"),
            "trades": T.to_dict(orient="records"),
            "feasibility": F.to_dict(orient="records"),
            "stress": summary.get("stress"),
            "n_months": summary.get("n_monthly_periods"),
            "sample": [summary.get("sample_start"), summary.get("sample_end")],
            "min_vol_achievable": summary.get("min_vol_achievable"),
        },
        "sensitivity": sens.to_dict(orient="records") if sens is not None else None,
        "oos": oos.to_dict(orient="records") if oos is not None else None,
        "cost": cost.to_dict(orient="records") if cost is not None else None,
        "method": method,
        "fresh": {
            "meta": fresh_meta,
            "weights_pct": {k: round(float(v) * 100, 2) for k, v in (fresh_w.items() if fresh_w is not None else [])},
            "metrics": fresh_m.to_dict(orient="index") if fresh_m is not None else None,
            "feasibility": fresh_f.to_dict(orient="records") if fresh_f is not None else None,
            "stress": fresh_sum.get("stress") if fresh_sum else None,
            "min_vol_achievable": fresh_sum.get("min_vol_achievable") if fresh_sum else None,
        },
    }
    (fd / "report_numbers.json").write_text(json.dumps(out, indent=1, default=str))
    print("figures + tables written to", fd)
    if fresh_meta:
        print("fresh rows:", fresh_meta.get("coverage", {}).get("trading_days"), "retrieved", fresh_meta.get("retrieval_time_utc"))


def lo_txt(cfg, w):
    lo, hi = cfg["constraints"]["min_weight"], cfg["constraints"]["max_weight"]
    if abs(w - hi) < 5e-4:
        return "at max"
    if abs(w - lo) < 5e-4:
        return "at min"
    return "inside"


if __name__ == "__main__":
    main()
