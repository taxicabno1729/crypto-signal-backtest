"""Walk-forward backtest for two rule-based crypto signals.

Design rules that keep the result honest:
  * Signals are rolling functions of PAST closes only (no future data).
  * A position decided at close t earns the return of day t+1 -> `signal.shift(1)`.
  * Parameters are chosen on the in-sample (train) window only; the reported
    metrics are computed solely on out-of-sample windows.
  * Every position change pays `cost_bps` on the traded notional.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Parameter grids searched inside each training window.
MA_GRID = [(10, 30), (20, 60), (15, 45), (30, 90)]
MR_GRID = [(10, 1.0), (20, 1.0), (20, 1.5), (30, 2.0)]


# --------------------------------------------------------------------------
# Signals: each returns a position in {0.0, 1.0} indexed by decision day t.
# --------------------------------------------------------------------------


def ma_crossover_signal(close: pd.Series, fast: int, slow: int) -> pd.Series:
    """Long while the fast moving average is above the slow one."""
    fast_ma = close.rolling(fast, min_periods=fast).mean()
    slow_ma = close.rolling(slow, min_periods=slow).mean()
    sig = (fast_ma > slow_ma).astype(float)
    sig[slow_ma.isna()] = np.nan
    return sig


def mean_reversion_signal(close: pd.Series, window: int, entry_z: float) -> pd.Series:
    """Long when price is `entry_z` standard deviations below its rolling mean."""
    mean = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std()
    z = (close - mean) / sd.replace(0.0, np.nan)
    sig = (z < -entry_z).astype(float)
    sig[z.isna()] = np.nan
    return sig


def to_positions(signal: pd.Series) -> pd.Series:
    """Map decision-day signal to the position earning that day's return.

    Shifting by one day is the no-lookahead guarantee: the position held during
    day t was decided on day t-1, using closes up to t-1 only.
    """
    return signal.shift(1).fillna(0.0)


def net_returns(
    close: pd.Series,
    signal: pd.Series,
    cost_bps: float,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return (net_returns, positions, turnover) for a signal."""
    positions = to_positions(signal)
    gross = positions * close.pct_change().fillna(0.0)
    turnover = positions.diff().abs()
    turnover.iloc[0] = abs(positions.iloc[0])
    cost = turnover * (cost_bps / 10_000.0)
    return gross - cost, positions, turnover


# --------------------------------------------------------------------------
# Walk-forward
# --------------------------------------------------------------------------


def _slice_sharpe(net: pd.Series, start: int, end: int) -> float:
    """Sharpe on a sub-slice, no annualisation needed for ranking."""
    r = net.iloc[start:end].to_numpy()
    if len(r) < 2:
        return -np.inf
    sd = float(np.std(r, ddof=1))
    return float(np.mean(r) / sd) if sd > 0 else -np.inf


def walk_forward(
    df: pd.DataFrame,
    strategy: str,
    cost_bps: float = 10.0,
    initial_train: int = 365,
    test_window: int = 90,
) -> dict:
    """Expanding-window walk-forward over one symbol's daily closes.

    Returns a dict with the concatenated OOS return series, per-fold records,
    and the concatenated OOS positions/benchmark.
    """
    close = df["close"].reset_index(drop=True)
    dates = df["date"].reset_index(drop=True)
    n = len(close)

    grid = MA_GRID if strategy == "ma_crossover" else MR_GRID
    # Precompute the net-return path for every parameter set (signals are causal).
    paths = {}
    for params in grid:
        sig = (
            ma_crossover_signal(close, *params)
            if strategy == "ma_crossover"
            else mean_reversion_signal(close, *params)
        )
        paths[params] = net_returns(close, sig, cost_bps)

    folds, oos_returns, oos_positions, oos_dates = [], [], [], []
    train_end = initial_train
    while train_end + test_window <= n:
        test_end = train_end + test_window
        # Pick params using IN-SAMPLE data only.
        best = max(
            grid,
            key=lambda p: _slice_sharpe(paths[p][0], 0, train_end),
        )
        net, positions, _ = paths[best]
        oos_returns.append(net.iloc[train_end:test_end].to_numpy())
        oos_positions.append(positions.iloc[train_end:test_end].to_numpy())
        oos_dates.extend(dates.iloc[train_end:test_end].tolist())
        folds.append(
            {
                "train": f"{dates.iloc[0]}..{dates.iloc[train_end - 1]}",
                "test": f"{dates.iloc[train_end]}..{dates.iloc[test_end - 1]}",
                "selected_params": list(best),
                "oos_n": test_window,
            }
        )
        train_end = test_end

    oos_returns = (
        np.concatenate(oos_returns) if oos_returns else np.array([])
    )
    oos_positions = (
        np.concatenate(oos_positions) if oos_positions else np.array([])
    )

    # Buy-and-hold benchmark over the identical OOS dates.
    if oos_dates:
        bench = close.pct_change().fillna(0.0)
        bench_idx = dates[dates.isin(oos_dates)].index
        benchmark = bench.iloc[bench_idx].to_numpy()
    else:
        benchmark = np.array([])

    return {
        "oos_returns": oos_returns,
        "oos_positions": oos_positions,
        "benchmark_returns": benchmark,
        "oos_dates": oos_dates,
        "folds": folds,
    }
