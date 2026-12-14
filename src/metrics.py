"""Performance metrics for a daily return series.

All functions are pure and operate on a 1-D array of daily simple returns,
so they can be checked against hand-computed values in tests.
"""
from __future__ import annotations

import numpy as np

TRADING_DAYS = 365  # crypto trades every day


def equity_curve(returns: np.ndarray) -> np.ndarray:
    """Compounded equity starting at 1.0 (length n+1, day-0 value included)."""
    return np.concatenate([[1.0], np.cumprod(1.0 + returns)])


def annualised_return(returns: np.ndarray) -> float:
    """Compound annual growth rate over the sample."""
    if len(returns) == 0:
        return 0.0
    total = float(np.prod(1.0 + returns))
    if total <= 0:
        return -1.0
    return total ** (TRADING_DAYS / len(returns)) - 1.0


def sharpe(returns: np.ndarray, rf: float = 0.0) -> float:
    """Annualised Sharpe ratio (sample std, ddof=1)."""
    if len(returns) < 2:
        return 0.0
    excess = returns - rf / TRADING_DAYS
    sd = float(np.std(excess, ddof=1))
    if sd == 0:
        return 0.0
    return float(np.mean(excess) / sd * np.sqrt(TRADING_DAYS))


def max_drawdown(returns: np.ndarray) -> float:
    """Largest peak-to-trough decline of the equity curve (negative number)."""
    if len(returns) == 0:
        return 0.0
    eq = equity_curve(returns)
    peak = np.maximum.accumulate(eq)
    return float(np.min(eq / peak - 1.0))


def hit_rate(returns: np.ndarray, positions: np.ndarray | None = None) -> float:
    """Fraction of *active* days with a positive return.

    Days where the strategy holds no position are excluded, otherwise a
    long/flat strategy is penalised for correctly sitting in cash.
    """
    r = np.asarray(returns)
    if positions is not None:
        r = r[np.asarray(positions) != 0]
    if len(r) == 0:
        return 0.0
    return float(np.mean(r > 0))


def summarise(returns: np.ndarray, positions: np.ndarray | None = None) -> dict:
    """Bucket every headline metric into one dict."""
    return {
        "annualised_return": round(annualised_return(returns), 4),
        "sharpe": round(sharpe(returns), 4),
        "max_drawdown": round(max_drawdown(returns), 4),
        "hit_rate": round(hit_rate(returns, positions), 4),
        "n_periods": int(len(returns)),
    }
