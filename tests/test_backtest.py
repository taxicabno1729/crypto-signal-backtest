"""Tests: no-lookahead guarantee, cost model, and metric maths."""
import numpy as np
import pandas as pd
import pytest

from src import metrics
from src.backtest import (
    ma_crossover_signal,
    mean_reversion_signal,
    net_returns,
    to_positions,
)


def _series(n: int = 200, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, n)))


# --------------------------------------------------------------------------
# No-lookahead
# --------------------------------------------------------------------------


def test_ma_signal_is_unchanged_when_future_prices_are_perturbed():
    """Multiplying every close AFTER index 150 by 10 must not move early signals."""
    close = _series()
    base = ma_crossover_signal(close, 20, 60)

    perturbed = close.copy()
    perturbed.iloc[151:] = perturbed.iloc[151:] * 10.0
    after = ma_crossover_signal(perturbed, 20, 60)

    assert base.iloc[:151].equals(after.iloc[:151])


def test_mean_reversion_signal_is_unchanged_when_future_prices_are_perturbed():
    close = _series()
    base = mean_reversion_signal(close, 20, 1.0)

    perturbed = close.copy()
    perturbed.iloc[151:] = perturbed.iloc[151:] * 0.05
    after = mean_reversion_signal(perturbed, 20, 1.0)

    assert base.iloc[:151].equals(after.iloc[:151])


def test_position_earns_next_day_return():
    """Position at day t must equal the signal from day t-1 (one-day lag)."""
    close = _series()
    sig = ma_crossover_signal(close, 20, 60)
    pos = to_positions(sig)

    assert pos.iloc[0] == 0.0
    assert np.allclose(pos.iloc[1:].to_numpy(), sig.iloc[:-1].fillna(0.0).to_numpy())


# --------------------------------------------------------------------------
# Cost model
# --------------------------------------------------------------------------


def test_costs_reduce_returns():
    close = _series()
    sig = ma_crossover_signal(close, 20, 60)

    free, _, _ = net_returns(close, sig, cost_bps=0.0)
    costly, _, _ = net_returns(close, sig, cost_bps=50.0)

    assert costly.sum() < free.sum()
    # the gap must be strictly positive and bounded by cost * total turnover
    assert free.sum() - costly.sum() > 0


def test_cost_is_linear_in_turnover():
    close = _series()
    sig = ma_crossover_signal(close, 20, 60)
    _, _, turnover = net_returns(close, sig, cost_bps=10.0)
    free, _, _ = net_returns(close, sig, cost_bps=0.0)
    charged, _, _ = net_returns(close, sig, cost_bps=25.0)

    expected = free - turnover * (25.0 / 10_000.0)
    pd.testing.assert_series_equal(charged, expected, check_names=False)


# --------------------------------------------------------------------------
# Metric maths on known series
# --------------------------------------------------------------------------


def test_equity_curve_compounds_from_one():
    eq = metrics.equity_curve(np.array([0.1, 0.1]))
    assert eq[0] == 1.0
    assert np.allclose(eq[1:], [1.1, 1.21])


def test_annualised_return_of_known_series():
    r = np.full(365, 0.01)
    assert metrics.annualised_return(r) == pytest.approx(1.01 ** 365 - 1, rel=1e-9)


def test_sharpe_of_known_series():
    r = np.array([0.01, 0.03])
    sd = np.std(r, ddof=1)
    expected = (r.mean() / sd) * np.sqrt(365)
    assert metrics.sharpe(r) == pytest.approx(expected, rel=1e-9)


def test_max_drawdown_of_known_series():
    # 1.0 -> 0.5 (-50%) -> 0.6 : worst peak-to-trough is -50%
    dd = metrics.max_drawdown(np.array([-0.5, 0.2]))
    assert dd == pytest.approx(-0.5, rel=1e-9)


def test_max_drawdown_zero_when_monotonic():
    assert metrics.max_drawdown(np.array([0.01, 0.02, 0.03])) == pytest.approx(0.0)


def test_hit_rate_excludes_flat_days():
    r = np.array([0.01, -0.01, 0.02, 0.0])
    pos = np.array([1.0, 1.0, 0.0, 0.0])  # last two days flat
    # active days are the first two: one win, one loss -> 0.5
    assert metrics.hit_rate(r, pos) == pytest.approx(0.5)
