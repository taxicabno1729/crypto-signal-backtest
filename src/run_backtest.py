#!/usr/bin/env python3
"""Run the walk-forward backtests and write results.json + an equity-curve chart.

    python3 -m src.run_backtest
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import metrics
from src.backtest import walk_forward
from src.plot import save_equity_curve

DATA = Path("data/btc_eth_daily.csv")
OUT = Path("results.json")
COST_BPS = 10.0
STRATEGIES = ["ma_crossover", "mean_reversion"]
SYMBOLS = ["BTC", "ETH"]


def main() -> int:
    df = pd.read_csv(DATA)
    df["date"] = pd.to_datetime(df["date"])

    results: dict = {
        "config": {
            "cost_bps": COST_BPS,
            "initial_train_days": 365,
            "test_window_days": 90,
            "weighting": "fully invested in one asset at a time (long/flat)",
            "data_source": "Binance daily klines (BTCUSDT/ETHUSDT)",
            "metrics_scope": "out-of-sample windows only",
        },
        "strategies": {},
    }
    curves: dict[str, np.ndarray] = {}

    for symbol in SYMBOLS:
        sym = df[df["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        for strat in STRATEGIES:
            wf = walk_forward(sym, strat, cost_bps=COST_BPS)
            r = wf["oos_returns"]
            pos = wf["oos_positions"]
            row = metrics.summarise(r, pos)
            row["turnover"] = round(
                float(np.mean(np.abs(np.diff(pos, prepend=0.0)))), 4
            )
            row["n_windows"] = len(wf["folds"])
            row["benchmark_buy_hold"] = metrics.summarise(
                wf["benchmark_returns"]
            )
            row["folds"] = wf["folds"]
            results["strategies"][f"{symbol}:{strat}"] = row
            curves[f"{symbol} {strat}"] = metrics.equity_curve(r)

    # Buy-and-hold benchmark on the same OOS dates per symbol (first strategy's dates).
    for symbol in SYMBOLS:
        sym = df[df["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        wf = walk_forward(sym, STRATEGIES[0], cost_bps=COST_BPS)
        curves[f"{symbol} buy&hold"] = metrics.equity_curve(wf["benchmark_returns"])

    why = save_equity_curve(curves, "equity_curve", "Walk-forward OOS equity")
    results["equity_curve_artifact"] = why

    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {OUT} (chart: {why})")
    print(f"{'strategy':28} {'ann_ret':>8} {'sharpe':>7} {'maxdd':>7} {'hit':>6} {'turn':>6}")
    for k, v in results["strategies"].items():
        print(
            f"{k:28} {v['annualised_return']:8.4f} {v['sharpe']:7.3f} "
            f"{v['max_drawdown']:7.3f} {v['hit_rate']:6.3f} {v['turnover']:6.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
