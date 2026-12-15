# Constrained Portfolio Construction & Risk-Return Comparison

A reproducible, independently verified workflow that builds a **maximum-Sharpe
portfolio subject to hard constraints**, compares it against equal-weight and
buy-and-hold on identical data and definitions, and proves the result is
internally consistent with a separate check program that never imports the
optimiser's code.

Built for **IEDA4000H — Finance with AI Agents** (HKUST, IEDA).

---

## Quick start

```bash
# 1. Install the dependencies
pip install numpy pandas scipy matplotlib

# 2. Run the whole workflow (data -> optimise -> risk -> check -> figures)
python scripts/run_all.py --config data/config.json
```

That single command is the starting point. It prints each stage as it runs and
ends with the optimiser status, the weights, and the verification verdict.

Expected end state in `outputs/`:

```
weights.csv  metrics.csv  feasibility.csv  feasibility.log  trades.csv
bh_drift.csv  prices_clean.csv  prices_clean_metadata.json
optimize_summary.json  verification_report.md
oos_comparison.csv  sensitivity.csv  cost_sensitivity.csv  method_comparison.json
```

If your interpreter is not the one holding the packages, point the runner at it:

```bash
PORTFOLIO_PYTHON=/path/to/python python scripts/run_all.py --config data/config.json
```

### Run a single stage

```bash
python scripts/fetch_prices.py --config data/config.json \
    --output outputs/prices_clean.csv --meta outputs/prices_clean_metadata.json

python scripts/optimize.py --config data/config.json \
    --prices outputs/prices_clean.csv --output-dir outputs

python scripts/robustness.py --config data/config.json \
    --prices outputs/prices_clean.csv --output-dir outputs

python scripts/check.py --config data/config.json \
    --outputs-dir outputs --report outputs/verification_report.md   # exit 4 on FAIL

python scripts/make_figures.py --config data/config.json \
    --outputs-dir outputs --figures-dir report/figures
```

---

## What it does

| Stage (WorkSwarm agent role) | Script | Output |
|---|---|---|
| **Data** | `scripts/fetch_prices.py` | validated daily adjusted close + retrieval metadata |
| **Optimise** | `scripts/optimize.py` | weights, metrics, feasibility table, stress tests |
| **Risk** | `scripts/optimize.py`, `scripts/robustness.py` | benchmark comparison, out-of-sample, sensitivity, costs |
| **Check** | `scripts/check.py` | `verification_report.md` with an independent verdict |

**Objective.** Maximise Sharpe subject to `sum(w) = 1`,
`min_weight <= w_i <= max_weight`, `volatility <= target_volatility`, with
`volatility = sqrt(12 * w' Sigma w)` and `sharpe = (12 * w'mu - rf) / vol`.
Solved with SciPy SLSQP from many starting points (equal weight, random
Dirichlet points clipped to the box, corner-biased starts).

**Conventions (stated once, applied to every portfolio).** Monthly simple
returns compounded from daily returns; `rf` annualised and consistent;
annualised return reported as the geometric CAGR of the monthly-rebalanced
portfolio path; annualised volatility `sqrt(12 * w' Sigma w)`.

---

## Results — base case

Config: `data/config.json` — AAPL, MSFT, GOOGL, AMZN, JPM, XOM; 2022-01-01 to
2025-12-31; `rf = 4%`; max weight 30%, min weight 5%, target volatility 18%.

Weights: **XOM 30.00%**, **GOOGL 28.49%**, **JPM 26.51%**, AAPL / MSFT / AMZN
at the 5% floor.

| Portfolio | Ann. return | Volatility | Sharpe | Max weight |
|---|---:|---:|---:|---:|
| **Optimized** | **22.25%** | **17.05%** | **1.04** | 30.0% |
| Equal-Weight | 17.87% | 17.91% | 0.79 | 16.7% |
| Buy & Hold | 18.41% | 17.43% | 0.83 | 39.5% |
| AAPL | 11.13% | 25.19% | 0.38 | 100% |
| MSFT | 10.54% | 22.46% | 0.38 | 100% |
| GOOGL | 21.44% | 29.21% | 0.68 | 100% |
| AMZN | 7.88% | 33.53% | 0.27 | 100% |
| JPM | 21.97% | 25.32% | 0.76 | 100% |
| XOM | 21.55% | 25.43% | 0.74 | 100% |

**Check verdict: PASS** — 12 checks, including 40,000 random feasible
two-asset nudges that found no nearby portfolio with a higher Sharpe.

### Honest findings

- **Out-of-sample the advantage reverses.** Fitting on 2022–23 and testing on
  2024–25 gives 24.1% / Sharpe 1.74 for the optimised portfolio, versus 28.2%
  / 1.93 for equal-weight and 25.3% / 1.89 for min-variance. The headline
  Sharpe is partly an in-sample fit.
- **A volatility target can be unreachable.** Under the 5%–30% bounds the
  minimum achievable volatility is 15.72%, so a 12–14% target is infeasible.
  The tool reports that instead of returning a violating portfolio.
- **Costs are small but not zero.** 35% one-way turnover against equal-weight;
  at 10 bps one-way that is a 0.035% drag on initial wealth.

---

## Fresh-run evidence (reuse test)

A different user, different inputs, same pipeline —
`examples/fresh_case/` (NVDA, META, TSLA, NFLX, AMD; 2023–2025; `rf = 4.5%`;
max 35%, min 10%, target volatility 25%):

```bash
python scripts/run_all.py --config examples/fresh_case/config.json
```

| Portfolio | Ann. return | Volatility | Sharpe |
|---|---:|---:|---:|
| Optimized (META 35%, NFLX 35%, NVDA/TSLA/AMD 10%) | 72.40% | 28.19% | 1.95 |
| Equal-Weight | 80.53% | 31.99% | 1.90 |
| Buy & Hold | 104.39% | 37.79% | 1.99 |

**Verdict: `PASS with flagged constraint`** — with a 10% floor the minimum
achievable volatility is 28.19%, above the 25% target, so the run is marked
`vol_target_infeasible` and returns the closest feasible (minimum-variance)
portfolio. The target is reported as unreachable, never silently ignored.

---

## Verification design

`scripts/check.py` recomputes every headline number from the **saved output
files** with plain NumPy:

- volatility vs `sqrt(w' * 12 * Sigma * w)`;
- CAGR vs the compounded monthly portfolio path;
- Sharpe vs `(mean monthly * 12 - rf) / volatility`;
- the equal-weight benchmark rebuilt from scratch;
- the optimised Sharpe compared against an independently computed
  inverse-volatility heuristic;
- local optimality probed with 40,000 random feasible two-asset nudges;
- constraint feasibility re-checked by plain arithmetic, including the
  unreachable-target case.

It imports nothing from `optimize.py`, so an optimiser bug cannot hide behind
a shared code path. On failure it writes `FAIL` and exits with code 4.

---

## Repository layout

```
data/config.json                 base case config
data/discipline_case.json        tighter max-weight showcase
examples/fresh_case/             fresh-case reuse test (tickers, config, outputs)
examples/discipline_case/        showcase run outputs
outputs/                         base-case outputs (committed for review)
report/figures/                  figures and LaTeX tables used in the report
scripts/run_all.py               single entry point
scripts/fetch_prices.py          data agent
scripts/optimize.py              optimise + risk agent
scripts/robustness.py            out-of-sample, sensitivity, cost, method comparison
scripts/check.py                 check agent (independent verification)
scripts/make_figures.py          figures + LaTeX tables from saved outputs
scripts/common.py                shared return/risk conventions
skills/portfolio-construction/SKILL.md    reusable Skill definition
evidence/                        4 evidence screenshots (data / optimise / check / fresh run)
publish_to_github.sh            one-command publish helper (see below)
```

---

## Publishing this repository

`publish_to_github.sh` sets the remote and pushes `main` in one step:

```bash
./publish_to_github.sh
```

It expects an **empty public repository** named
`constrained-portfolio-construction` to exist under
`https://github.com/Felix413-cpu` first (do not initialise it with a README,
or the first push is rejected as non-fast-forward). If GitHub asks for
credentials, use a Personal Access Token with the `repo` scope as the
password.

> The automation that prepared this project (the WorkBuddy GitHub connector)
> is installed with read-only scope on the GitHub App, so it can inspect a
> repository but cannot create or write to one. The script exists because that
> final step needs a signed-in human being.

---

## Data acquisition

Prices come from the public Yahoo Finance chart API:

```
https://query1.finance.yahoo.com/v8/finance/chart/{TICKER}
    ?period1={start}&period2={end}&interval=1d&events=div,split
```

with `User-Agent: Mozilla/5.0`. The **adjusted close** is used so splits and
dividends are reflected consistently (GOOGL and AMZN each had one split in
the base window; NVDA and NFLX in the fresh window). The script retries on
HTTP 429, falls back to a 10-year range and filters client-side, then
validates the result: no missing values, no duplicate dates, no non-positive
prices, and no single-day move above 50%.

For repeat or offline runs, cache the CSVs and reuse them:

```bash
python scripts/fetch_prices.py --config data/config.json \
    --output outputs/prices_clean.csv --cache-dir .cache_prices
```

Data access is free and lawful, the sample is small, and the data is used for
research only — no live trading is involved.

---

## Requirements

- Python 3.9+
- `numpy`, `pandas`, `scipy`, `matplotlib`

Developed and run with Python 3.11, numpy 2.1.3, pandas 2.2.3, scipy 1.15.3,
matplotlib 3.10.0.

---

## Limitations

Historical mean and covariance estimate the future, and the out-of-sample stage
shows the advantage can reverse. Headline metrics exclude transaction costs,
taxes and rebalancing rules (only a static one-way cost estimate is given).
The optimiser is long-only: no leverage, no short positions, no currency
hedging, no options. Results depend on the universe and the window. This is
research tooling, not investment advice.

---

## Attribution

Code and report were produced with AI assistance. Every numerical claim in the
report is regenerated by the scripts and re-verified by `check.py`; the author
is responsible for the final claims. Prices are from the public Yahoo Finance
chart API and are used for research only.

## openJiuwen

This workflow is packaged as a reusable Skill and contributed to openJiuwen:

**https://github.com/openJiuwen-ai/jiuwenswarm**

The Skill definition lives in
[`skills/portfolio-construction/SKILL.md`](skills/portfolio-construction/SKILL.md),
which documents the scope, inputs, outputs, procedure, checks and failure
handling so that a new user can run the same pipeline on their own universe.
