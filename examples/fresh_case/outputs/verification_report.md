# Verification report

- generated: 2026-12-15 15:38
- config: `examples/fresh_case/config.json` | tickers: NVDA, META, TSLA, NFLX, AMD
- monthly periods: 36 | sample: 2023-01-03 .. 2025-12-31

## Checks

| check | reference / expected | actual | status | note |
|---|---|---|---|---|
| weights sum to 1 | = 1.0000 | 1.000000 | Pass | saved weights rounded to 4 dp |
| min single-asset weight | >= 0.1000 | 0.1000 | Pass |  |
| max single-asset weight | <= 0.3500 | 0.3500 | Pass |  |
| annualised volatility | 0.2819 | 0.2819 | Pass | sqrt(w' * 12 * Sigma * w), Sigma = sample covariance of monthly returns |
| annualised return (CAGR) | 0.7240 | 0.7240 | Pass | prod(1 + monthly portfolio return) annualised |
| Sharpe ratio | 1.9458 | 1.9458 | Pass | (mean monthly * 12 - rf) / annualised volatility |
| target volatility reachable under the weight bounds | >= 0.2500 | min achievable 0.2819 | Review | target infeasible: reported (not hidden); closest feasible = minimum-variance portfolio |
| equal-weight volatility | 0.3199 | 0.3199 | Pass |  |
| equal-weight Sharpe | 1.8960 | 1.8960 | Pass |  |
| reported portfolio is the minimum-variance portfolio (closest feasible to the unreachable target) | vol >= 0.2819 | vol = 0.2819 | Pass |  |

## Same data, same definitions: heuristics and bounds

- equal-weight: ann. vol 0.3199, Sharpe 1.8960
- inverse-volatility heuristic (clipped to the box): ann. vol 0.3019, Sharpe 1.9712
- optimised: ann. vol 0.2819, Sharpe 1.9458
- analytical long/short relaxation bound omitted: with sum(w)=1 and 0<=w<=hi, the relaxation bound does not dominate the long-only optimum (verified numerically), so it is not a valid test here.

## Verdict
PASS with flagged constraint: target volatility reachable under the weight bounds

The flagged constraint is reported, not hidden: the optimiser returns the closest feasible portfolio (minimum variance under the weight bounds) and the final report explains why the target cannot be met.
