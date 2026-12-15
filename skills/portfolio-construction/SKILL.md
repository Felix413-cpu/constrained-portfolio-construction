---
name: portfolio-construction
description: Constrained portfolio construction with an independently verified max-Sharpe optimiser. Use when the user asks to build a portfolio from a ticker list under weight bounds and/or a target volatility, to compare a portfolio against equal-weight and buy-and-hold on identical data and definitions, or to verify that published portfolio weights and risk metrics are internally consistent. Handles infeasible volatility targets explicitly instead of returning a violating portfolio.
---

# Portfolio Construction (constrained max-Sharpe, verified)

Builds a portfolio that maximises the Sharpe ratio subject to hard constraints,
compares it against simple benchmarks on the same data, and independently
recomputes every headline number to prove the result is internally consistent.

## Scope

**Use this skill when** the request involves any of:

- picking weights across a list of assets under a maximum weight, a minimum
  weight, and/or a target volatility;
- comparing an optimised portfolio with equal-weight or buy-and-hold;
- auditing a portfolio table for feasibility (do the weights sum to 1, do they
  respect the bounds, does the reported volatility match the weights);
- a volatility target that may be unreachable under the weight bounds.

**Do not use this skill for** live or intraday trading, options or derivatives,
short selling (the optimiser is long-only), tax-aware lot selection, or
investment advice. Historical estimation error is the dominant risk; this
skill reports an out-of-sample check rather than a forecast.

## Inputs

A single JSON config file:

| field | meaning |
|---|---|
| `tickers` | list of Yahoo Finance symbols, at least 2 |
| `start_date`, `end_date` | inclusive sample window (ISO `YYYY-MM-DD`) |
| `risk_free_rate` | annual risk-free rate as a decimal (e.g. `0.04`) |
| `constraints.max_weight` | upper bound on every single weight |
| `constraints.min_weight` | lower bound on every single weight |
| `constraints.target_volatility` | annualised volatility ceiling (decimal) |
| `benchmark` | `"equal_weight"` |
| `price_adjust` | `"adj_close"` (split/dividend adjusted close) |
| `return_frequency` | `"monthly"` |
| `method` | `"max_sharpe_slsqp"` |
| `stress_test.vol_targets` | list of `[lo, hi]` volatility bands to test for feasibility |

Minimum viable config: tickers, dates, risk-free rate, and the three
constraints. `stress_test` is optional.

## Outputs

Written to the output directory (`outputs/` by default):

| file | content |
|---|---|
| `prices_clean.csv` | validated daily adjusted close, one column per ticker |
| `prices_clean_metadata.json` | retrieval time, split/dividend events, validation results |
| `weights.csv` | final weights per ticker |
| `metrics.csv` | annualised return, volatility, Sharpe, max weight for the portfolio, benchmarks and each single asset |
| `feasibility.csv` | one row per constraint with reference value, actual value and Pass/Review status |
| `feasibility.log` | human-readable log including the stress tests |
| `trades.csv` | move from equal-weight to the optimised weights |
| `bh_drift.csv` | buy-and-hold weight drift over time |
| `optimize_summary.json` | optimiser status, minimum achievable volatility, markdown tables |
| `verification_report.md` | independent check results and the final verdict |
| `oos_comparison.csv`, `sensitivity.csv`, `cost_sensitivity.csv`, `method_comparison.json` | robustness results |

## Procedure

Run the whole pipeline with one command:

```bash
python scripts/run_all.py --config data/config.json
```

The stages, each independently runnable:

```bash
# 1. Data agent - fetch and validate prices
python scripts/fetch_prices.py --config data/config.json \
    --output outputs/prices_clean.csv --meta outputs/prices_clean_metadata.json

# 2/3. Optimise + Risk agent - solve and score
python scripts/optimize.py --config data/config.json \
    --prices outputs/prices_clean.csv --output-dir outputs

python scripts/robustness.py --config data/config.json \
    --prices outputs/prices_clean.csv --output-dir outputs

# 4. Check agent - independent verification (exit code 4 on FAIL)
python scripts/check.py --config data/config.json \
    --outputs-dir outputs --report outputs/verification_report.md
```

Offline / repeat runs: `fetch_prices.py --cache-dir <dir>` reuses per-ticker
CSV caches instead of calling the network.

### Method

1. **Data.** Daily adjusted close from the public Yahoo Finance chart API.
   Validate before analysis: no missing values, no duplicate dates, no
   non-positive prices, no single-day move above 50%. Record the retrieval
   timestamp and the split events seen in the window.
2. **Returns.** Monthly simple returns, compounded from daily returns inside
   each calendar month. `mu` = mean monthly return, `Sigma` = sample
   covariance of monthly returns.
3. **Objective.** Maximise Sharpe subject to `sum(w) = 1`,
   `min_weight <= w_i <= max_weight`, `volatility <= target_volatility`, where
   `volatility = sqrt(12 * w' Sigma w)` and
   `sharpe = (12 * w'mu - rf) / volatility`. Solved with SciPy SLSQP from
   many starting points (equal weight, random Dirichlet points clipped to the
   box, corner-biased starts); the best feasible solution is kept.
4. **Feasibility probe.** Before solving, compute the minimum-variance
   portfolio under the box alone. If its volatility exceeds the target, the
   target is unreachable: return the minimum-variance portfolio, set
   `optimizer_status = "vol_target_infeasible"`, and record
   `min_vol_achievable`.
5. **Benchmarks.** Equal-weight rebalanced monthly; buy-and-hold with equal
   money and drifting weights. Same data, same frequency, same risk-free rate.
6. **Check.** Recompute every headline number from the saved files with plain
   NumPy, without importing the optimiser's code.

## Checks (the Check agent)

`check.py` re-derives from the saved outputs and writes
`verification_report.md`:

- weights sum to 1, every weight within `[min_weight, max_weight]`;
- annualised volatility equals `sqrt(w' * 12 * Sigma * w)`;
- annualised return equals the CAGR of the compounded monthly portfolio path;
- Sharpe equals `(mean monthly * 12 - rf) / volatility`;
- the equal-weight benchmark rebuilt from scratch matches `metrics.csv`;
- the optimised Sharpe exceeds the equal-weight and inverse-volatility
  heuristics computed independently;
- 40,000 random two-asset nudges within +/- 0.02 (bounds enforced) find no
  nearby feasible portfolio with a higher Sharpe;
- when the target volatility is unreachable, a `Review` row records the
  minimum achievable volatility instead of silently passing.

**Verdict:** `PASS`, `PASS with flagged constraint`, or `FAIL`. `FAIL` exits
with code 4 so a pipeline stops rather than publishing a broken result.

## Failure handling

| situation | behaviour |
|---|---|
| config invalid (fewer than 2 tickers, duplicate tickers, `lo > hi`, `lo*n > 1` or `hi*n < 1`, implausible target volatility) | `validate_config` lists the problems and the run stops before fetching data |
| volatility target unreachable under the weight bounds | minimum-variance portfolio returned, `optimizer_status = "vol_target_infeasible"`, `min_vol_achievable` recorded, check verdict becomes `PASS with flagged constraint` |
| Yahoo rate-limits the request | retry with backoff, then fall back to a 10-year range and filter client-side |
| price series with gaps or non-positive values | rejected before optimisation; the failure is reported, not imputed |
| `check.py` finds a mismatch | verdict `FAIL`, exit code 4 |

## Limitations

- Historical mean and covariance are the estimates of the future; the
  out-of-sample stage shows the advantage can reverse.
- The headline metrics exclude transaction costs, taxes and rebalancing rules;
  only a static one-way cost estimate is provided.
- Long-only, no leverage, no short positions, no currency hedging.
- Results are sample-dependent: a different universe or window gives
  different weights.
- Research tooling, not investment advice.

## Files

```
data/config.json              base case config
data/discipline_case.json     tighter max-weight showcase
examples/fresh_case/          fresh-case reuse test (different tickers and window)
scripts/run_all.py            single entry point for the whole pipeline
scripts/fetch_prices.py       data agent
scripts/optimize.py           optimise + risk agent
scripts/robustness.py         out-of-sample, sensitivity, cost, method comparison
scripts/check.py              check agent (independent verification)
scripts/make_figures.py       figures and LaTeX tables from the saved outputs
scripts/common.py             shared conventions (return frequency, annualisation)
skills/portfolio-construction/SKILL.md   this file
```

## Attribution

Prices come from the public Yahoo Finance chart API and are used for research
only; the sample is small and the access is free and lawful. Code and report
were produced with AI assistance; every number is regenerated by the scripts
and verified by `check.py`.
