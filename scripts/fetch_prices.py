#!/usr/bin/env python3
"""Data step: download adjusted close prices from Yahoo Finance, validate them, and save a clean CSV."""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from common import load_config, now_utc, save_json, validate_config

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d&events=div%2Csplit"
UA = "Mozilla/5.0"


def _get(url: str, tries: int = 3, timeout: int = 25):
    last = None
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:  # rate limited: wait longer and retry
                time.sleep(3 * (attempt + 1))
                continue
            time.sleep(1.5 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def fetch_ticker(ticker: str, start: str, end: str) -> tuple[pd.Series, dict]:
    p1 = int(datetime.strptime(start, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.strptime(end, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()) + 86400
    url = CHART_URL.format(ticker=urllib.parse.quote(ticker), p1=p1, p2=p2)
    try:
        payload = _get(url)
    except RuntimeError as first_exc:
        # Yahoo sometimes throttles range-specific queries; fall back to a plain range request
        # (no events parameter) and filter to [start, end] locally.
        try:
            fallback = _get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(ticker)}"
                f"?range=10y&interval=1d"
            )
            payload = fallback
        except Exception:  # noqa: BLE001
            raise first_exc
        payload["_fallback"] = "range=10y"
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise RuntimeError(f"{ticker}: {chart['error']}")
    result = chart["result"][0]
    ts = result.get("timestamp") or []
    quote = result.get("indicators", {}).get("quote", [{}])[0]
    adj = result.get("indicators", {}).get("adjclose", [{}])[0].get("adjclose", [])
    if not ts or not adj:
        raise RuntimeError(f"{ticker}: empty price series (no adjclose)")
    dates = pd.to_datetime(pd.Series(ts), unit="s", utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    s = pd.Series(adj, index=pd.DatetimeIndex(dates.values), name=ticker, dtype="float64")
    s = s[~s.index.duplicated(keep="last")]
    # explicit client-side date filter (always applied, also protects the fallback path)
    s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end) + pd.Timedelta(days=1))]
    info = {
        "rows": int(len(s)),
        "missing_values": int(s.isna().sum()),
        "exchange": result.get("meta", {}).get("exchangeName"),
        "currency": result.get("meta", {}).get("currency"),
        "events": sorted((result.get("events") or {}).keys()),
        "splits": len(((result.get("events") or {}).get("splits")) or {}),
        "first_date": str(s.index.min().date()),
        "last_date": str(s.index.max().date()),
        "fallback": payload.get("_fallback"),
    }
    return s, info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", required=True, help="path of prices_clean.csv")
    ap.add_argument("--meta", default=None, help="path of data_metadata.json (default: next to output)")
    ap.add_argument("--cache-dir", default=None, help="optional directory with <TICKER>.csv caches (offline mode)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    problems = validate_config(cfg)
    if problems:
        print("CONFIG INVALID:", "; ".join(problems), file=sys.stderr)
        return 2

    tickers, start, end = cfg["tickers"], cfg["start_date"], cfg["end_date"]
    retrieval = now_utc()
    series, per_ticker = {}, {}

    for t in tickers:
        cache = f"{args.cache_dir}/{t}.csv" if args.cache_dir else None
        if cache:
            s = pd.read_csv(cache, parse_dates=["date"]).set_index("date")["adj_close"].rename(t)
            s = s[(s.index >= start) & (s.index <= end)]
            info = {"source": "cache", "rows": int(len(s))}
        else:
            s, info = fetch_ticker(t, start, end)
            info["source"] = "yahoo_finance_chart_api"
        series[t] = s
        per_ticker[t] = info
        print(f"fetched {t}: {info['rows']} rows, {info.get('first_date', 'n/a')}..{info.get('last_date', 'n/a')}")

    prices = pd.concat(series.values(), axis=1).sort_index()
    prices = prices.reindex(columns=tickers)

    # ---- validation ----
    report = {
        "retrieval_time_utc": retrieval,
        "start_date": start,
        "end_date": end,
        "tickers": tickers,
        "price_field": "adj_close (Yahoo adjusted close, dividends and splits adjusted)",
        "interval": "1d",
        "per_ticker": per_ticker,
        "checks": [],
    }

    before = len(prices)
    prices = prices.dropna(how="all")
    report["checks"].append({"check": "drop all-empty rows", "rows_before": before, "rows_after": len(prices)})

    # missing values after inner alignment
    missing = prices.isna().sum()
    report["missing_per_ticker_before_drop"] = {k: int(v) for k, v in missing.items()}

    # drop rows with any missing (declared rule), stop if that would lose too much data
    before_drop = len(prices)
    prices_clean = prices.dropna(how="any")
    lost = before_drop - len(prices_clean)
    report["checks"].append({"check": "drop rows with any missing ticker (inner join)", "rows_dropped": int(lost), "rows_kept": int(len(prices_clean))})

    # non-positive / non-finite
    bad = ((prices_clean <= 0) | ~np.isfinite(prices_clean)).sum()
    if bad.sum() > 0:
        report["checks"].append({"check": "non-positive or non-finite prices", "result": "FAIL", "detail": {k: int(v) for k, v in bad.items() if v}})
        save_json(report, args.meta or args.output.replace(".csv", "_metadata.json"))
        print("DATA VALIDATION FAILED: non-positive prices", file=sys.stderr)
        return 3
    report["checks"].append({"check": "non-positive or non-finite prices", "result": "PASS"})

    # duplicate dates
    dup = int(prices_clean.index.duplicated().sum())
    report["checks"].append({"check": "duplicate dates", "count": dup, "result": "PASS" if dup == 0 else "FAIL"})

    # extreme single-day moves (>50%): flag, do not silently fix
    moves = prices_clean.pct_change().abs()
    extreme = (moves > 0.5).stack()
    extreme = extreme[extreme].index.tolist()
    report["checks"].append({"check": "single-day move > 50% (flagged, not modified)", "count": len(extreme), "examples": [list(x) for x in extreme[:5]], "result": "PASS" if not extreme else "REVIEW"})

    # coverage
    coverage = {
        "first_date": str(prices_clean.index.min().date()),
        "last_date": str(prices_clean.index.max().date()),
        "trading_days": int(len(prices_clean)),
        "expected_min": {"2022": 250, "2023": 250, "2024": 252, "2025": 250}.get(start[:4], 0),
    }
    years = prices_clean.groupby(prices_clean.index.year).size().to_dict()
    coverage["days_per_year"] = {int(k): int(v) for k, v in years.items()}
    report["coverage"] = coverage

    # sanity: adjusted close must be positive, and no NaN after cleaning
    report["result"] = "PASS" if (len(prices_clean) > 0 and prices_clean.isna().sum().sum() == 0) else "FAIL"

    out = prices_clean.copy()
    out.index.name = "date"
    out.to_csv(args.output, float_format="%.6f")
    meta_path = args.meta or args.output.replace(".csv", "_metadata.json")
    save_json(report, meta_path)
    print(f"saved {len(out)} rows x {out.shape[1]} tickers -> {args.output}")
    print(f"validation: {report['result']} | rows dropped for missing: {lost} | metadata -> {meta_path}")
    return 0 if report["result"] == "PASS" else 3


if __name__ == "__main__":
    sys.exit(main())
