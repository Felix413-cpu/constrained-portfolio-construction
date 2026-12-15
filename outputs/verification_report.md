# Verification report

- generated: 2026-12-15 16:24
- config: `/Users/winter/WorkBuddy AI/2026-12-15-15-18-46/final-project/data/config.json` | tickers: AAPL, MSFT, GOOGL, AMZN, JPM, XOM
- monthly periods: 48 | sample: 2022-01-03 .. 2025-12-31

## Checks

| check | reference / expected | actual | status | note |
|---|---|---|---|---|
| weights sum to 1 | = 1.0000 | 1.000000 | Pass | saved weights rounded to 4 dp |
| min single-asset weight | >= 0.0500 | 0.0500 | Pass |  |
| max single-asset weight | <= 0.3000 | 0.3000 | Pass |  |
| annualised volatility | 0.1705 | 0.1705 | Pass | sqrt(w' * 12 * Sigma * w), Sigma = sample covariance of monthly returns |
| annualised return (CAGR) | 0.2225 | 0.2225 | Pass | prod(1 + monthly portfolio return) annualised |
| Sharpe ratio | 1.0368 | 1.0368 | Pass | (mean monthly * 12 - rf) / annualised volatility |
| target volatility | <= 0.1800 | 0.1705 | Pass |  |
| feasibility.csv agrees on volatility | Pass | Pass | Pass |  |
| equal-weight volatility | 0.1791 | 0.1791 | Pass |  |
| equal-weight Sharpe | 0.7894 | 0.7894 | Pass |  |
| optimised Sharpe > 0 and > simple heuristics | > max(equal 0.7894, inv-vol 0.8084) | 1.0368 | Pass |  |
| no nearby feasible reallocation improves Sharpe | <= 1.0368 | best found=1.0368 | Pass | 40,000 random two-asset nudges within +-0.02, bounds enforced |

## Same data, same definitions: heuristics and bounds

- equal-weight: ann. vol 0.1791, Sharpe 0.7894
- inverse-volatility heuristic (clipped to the box): ann. vol 0.1743, Sharpe 0.8084
- optimised: ann. vol 0.1705, Sharpe 1.0368
- analytical long/short relaxation bound omitted: with sum(w)=1 and 0<=w<=hi, the relaxation bound does not dominate the long-only optimum (verified numerically), so it is not a valid test here.

## Verdict
PASS
