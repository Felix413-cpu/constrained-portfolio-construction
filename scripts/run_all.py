#!/usr/bin/env python3
"""Run the full constrained-portfolio workflow end to end.

Starting command:

    python scripts/run_all.py --config data/config.json

Pipeline (each stage is one agent role of the WorkSwarm workflow):

    1. Data      -> fetch_prices.py    writes prices_clean.csv + metadata
    2. Optimise  -> optimize.py        writes weights / metrics / feasibility / trades
    3. Risk      -> optimize.py + robustness.py   writes metrics + OOS + sensitivity
    4. Check     -> check.py           writes verification_report.md, exit 4 on FAIL

Every stage is independently runnable; this script only chains them and prints a
short summary. It never invents results: if a stage fails the script stops and
reports the failing command instead of continuing with partial data.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# Python interpreter that owns numpy / pandas / scipy / matplotlib.
INTERPRETER = os.environ.get("PORTFOLIO_PYTHON", sys.executable)


def run(cmd: list[str]) -> None:
    print("\n$ " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise SystemExit(
            f"\n[run_all] stage failed with exit code {proc.returncode}: {' '.join(cmd)}"
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the constrained portfolio construction workflow end to end."
    )
    ap.add_argument(
        "--config",
        default=str(REPO_ROOT / "data" / "config.json"),
        help="Path to the JSON config (default: data/config.json)",
    )
    ap.add_argument(
        "--skip-robustness",
        action="store_true",
        help="Skip the optional robustness stage (out-of-sample, sensitivity, costs).",
    )
    ap.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip figure/table generation (matplotlib).",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="Optional directory with <TICKER>.csv price caches (offline mode). "
             "Used by fetch_prices.py so the workflow can run without network access.",
    )
    ap.add_argument(
        "--output-dir",
        default=None,
        help="Directory for the generated outputs "
             "(default: an 'outputs' directory next to the config file).",
    )
    args = ap.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        raise SystemExit(f"[run_all] config not found: {config_path}")

    # Output layout: the outputs directory is the one committed to the repo, so
    #   data/config.json                -> <repo>/outputs
    #   examples/fresh_case/config.json -> <repo>/examples/fresh_case/outputs
    # A fresh case therefore never overwrites the base results. An explicit
    # --output-dir always wins.
    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    elif config_path.parent.name == "data" and config_path.parent.parent == REPO_ROOT:
        out_dir = (REPO_ROOT / "outputs").resolve()
    else:
        out_dir = (config_path.parent / "outputs").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prices = out_dir / "prices_clean.csv"
    meta = out_dir / "prices_clean_metadata.json"
    figures_dir = (REPO_ROOT / "report" / "figures").resolve()

    print(f"[run_all] config    : {config_path}")
    print(f"[run_all] outputs   : {out_dir}")
    print(f"[run_all] figures   : {figures_dir}")
    print(f"[run_all] python    : {INTERPRETER}")

    # 1. Data agent
    fetch_cmd = [INTERPRETER, "scripts/fetch_prices.py",
                 "--config", str(config_path),
                 "--output", str(prices),
                 "--meta", str(meta)]
    if args.cache_dir:
        fetch_cmd += ["--cache-dir", str(args.cache_dir)]
    run(fetch_cmd)

    # 2/3. Optimise agent + risk metrics
    run([INTERPRETER, "scripts/optimize.py",
         "--config", str(config_path),
         "--prices", str(prices),
         "--output-dir", str(out_dir)])

    if not args.skip_robustness:
        run([INTERPRETER, "scripts/robustness.py",
             "--config", str(config_path),
             "--prices", str(prices),
             "--output-dir", str(out_dir)])

    # 4. Check agent - independent recomputation, exits 4 on FAIL
    run([INTERPRETER, "scripts/check.py",
         "--config", str(config_path),
         "--outputs-dir", str(out_dir),
         "--report", str(out_dir / "verification_report.md")])

    if not args.skip_figures:
        # Figures for an example case are written next to that case's outputs so
        # a fresh run never overwrites the base-case figures used in the report.
        fig_dir = (figures_dir if out_dir == (REPO_ROOT / "outputs").resolve()
                   else out_dir / "figures")
        run([INTERPRETER, "scripts/make_figures.py",
             "--config", str(config_path),
             "--outputs-dir", str(out_dir),
             "--figures-dir", str(fig_dir)])

    summary = out_dir / "optimize_summary.json"
    if summary.exists():
        data = json.loads(summary.read_text(encoding="utf-8"))
        print("\n[run_all] summary")
        print(f"  optimizer_status  : {data.get('optimizer_status')}")
        if data.get("min_vol_achievable") is not None:
            print(f"  min_vol_achievable: {data['min_vol_achievable']}")
        weights = out_dir / "weights.csv"
        if weights.exists():
            print("\n[run_all] weights.csv")
            print(weights.read_text(encoding="utf-8").rstrip())

    report = out_dir / "verification_report.md"
    if report.exists():
        verdict = [ln.strip() for ln in report.read_text(encoding="utf-8").splitlines()
                   if "verdict" in ln.lower()]
        print("\n[run_all] verification:", verdict[0] if verdict else "see report")

    print("\n[run_all] done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
