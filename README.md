# crypto-signal-backtest

Walk-forward backtest of two rule-based crypto signals on daily BTC/ETH data — with a committed `results.json`, an equity-curve chart, and tests that assert the no-lookahead guarantee.

The point of this repo is **honest out-of-sample reporting**: parameters are chosen on an expanding training window and the reported metrics come only from the windows that follow.

## Data

- `data/btc_eth_daily.csv` — 1,000 daily candles per symbol (BTC/ETH, 2024-03-20 → 2026-12-14), fetched from Binance public klines by `scripts/fetch_data.py`.
- The CSV is committed so CI runs offline. Refresh with `python3 scripts/fetch_data.py`.

## Methods

| Signal | Rule |
|---|---|
| MA crossover (momentum) | Long while `SMA(fast) > SMA(slow)`; grid: (10,30) (20,60) (15,45) (30,90) |
| Mean reversion | Long when price is `entry_z` std below its rolling mean; grid: (10,1.0) (20,1.0) (20,1.5) (30,2.0) |

Validation:
- **Expanding walk-forward**: initial train 365 days, test window 90 days, stepped 90 days → 7 OOS windows, 630 OOS days per strategy.
- **Parameter selection on train only**; OOS metrics reported.
- **No-lookahead**: signal at day *t* uses closes ≤ *t*; the position earning day *t*'s return is `signal.shift(1)`.
- **Costs**: 10 bps per unit of turnover (position change). Long/flat, fully invested in one asset at a time.

## Results (out-of-sample only)

| Strategy | Ann. return | Sharpe | Max DD | Hit rate | Turnover/day |
|---|---|---|---|---|---|
| BTC · MA crossover | −5.31% | −0.113 | −38.2% | 49.1% | 0.019 |
| BTC · mean reversion | −13.53% | −0.289 | −49.3% | 49.5% | 0.129 |
| ETH · MA crossover | **+10.17%** | **+0.436** | −46.9% | 51.5% | 0.016 |
| ETH · mean reversion | −6.04% | −0.070 | −43.9% | 47.6% | 0.048 |

Buy-and-hold over the same OOS dates: **BTC −27.01% (Sharpe −0.486)**, **ETH −16.37% (Sharpe +0.070)**.

Read this as: over this window the market fell, so both signals mostly lost less than holding. ETH MA crossover is the only one that beat its benchmark on both return and Sharpe. None of these is a money-making claim — three of four lose money after costs.

![Equity curve](equity_curve.svg)

## Assumptions & limitations

- **Single asset, long/flat, no leverage, no shorting.** A long/flat signal in a downtrend can only lose less.
- **10 bps cost** is a rough constant; real execution has spread, slippage and funding.
- **No parameter stability check** across folds — the grid is small (4 candidates) which limits, but does not remove, selection noise.
- **Daily closes only**; intraday fills and liquidity are ignored.
- **One sample** (1,000 days, 7 windows). Sharpe estimates on 630 days are noisy.
- The synthetic-free approach means there is no ground truth here — unlike a DGP, we cannot know the true edge.

## Reproduce

```bash
pip install -r requirements.txt
python3 scripts/fetch_data.py           # optional: refresh data (network)
python3 -m src.run_backtest             # writes results.json + equity_curve.svg
python3 -m pytest -q                    # 11 tests
```

## Tests

`tests/test_backtest.py` covers:
- perturbing prices after day *t* leaves signals up to *t* unchanged (both signals)
- position at *t* equals signal at *t−1* (one-day lag)
- costs reduce returns and scale linearly with turnover
- metric maths against hand-computed series (equity, CAGR, Sharpe, drawdown, hit rate)

## Layout

```
data/btc_eth_daily.csv      committed OHLCV (offline CI)
scripts/fetch_data.py       Binance klines fetcher
src/backtest.py             signals, position lag, cost model, walk-forward
src/metrics.py              CAGR, Sharpe, max drawdown, hit rate
src/plot.py                 equity-curve chart (matplotlib PNG or stdlib SVG)
src/run_backtest.py         main entry → results.json + equity_curve.svg
tests/test_backtest.py      11 tests
results.json                committed metrics + fold-by-fold records
```
