#!/usr/bin/env python3
"""Fetch daily OHLCV for BTC and ETH from Binance and write a committed CSV.

Run this only to refresh the data; CI uses the committed CSV and never hits the network.

    python scripts/fetch_data.py --days 1000 --out data/btc_eth_daily.csv
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

BASE = "https://api.binance.com/api/v3/klines"
SYMBOLS = {"BTCUSDT": "BTC", "ETHUSDT": "ETH"}
# 1000 daily candles is the max per request, so we request in pages.
MAX_PER_REQUEST = 1000


def fetch_symbol(symbol: str, days: int) -> list[list]:
    """Fetch `days` daily candles, newest last."""
    end_time = int(time.time() * 1000)
    start_time = end_time - days * 86_400_000
    rows: list[list] = []
    cursor = start_time
    while cursor < end_time:
        url = (
            f"{BASE}?symbol={symbol}&interval=1d"
            f"&startTime={cursor}&limit={MAX_PER_REQUEST}"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            batch = json.loads(resp.read().decode())
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + 86_400_000
        if len(batch) < MAX_PER_REQUEST:
            break
    return rows[-days:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=1000)
    ap.add_argument("--out", default="data/btc_eth_daily.csv")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = ["date,symbol,open,high,low,close,volume"]
    for symbol, name in SYMBOLS.items():
        candles = fetch_symbol(symbol, args.days)
        for c in candles:
            # Binance kline: [openTime, open, high, low, close, volume, ...]
            day = time.strftime("%Y-%m-%d", time.gmtime(c[0] / 1000))
            lines.append(
                f"{day},{name},{c[1]},{c[2]},{c[3]},{c[4]},{c[5]}"
            )
        print(f"{symbol}: {len(candles)} candles")

    out.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(lines) - 1} rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
