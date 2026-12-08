# algorithm_trading

A local app for building and backtesting daily trading strategies, starting with the
portfolio optimization models from a financial optimization course.
Design doc: [Algo lab: first strategy and app design](https://claude.ai/artifact/NpTSmwZbxffcKr6wBn2GXz).

*Personal research tool, not financial advice.*

## Quick start

```
python -m venv .venv
.venv\Scripts\activate            (Windows)   or   source .venv/bin/activate
pip install -e .[dev]
python -m pytest -q                # offline tests on synthetic data
python -m algo run configs/min_variance_us10.yaml
```

The run fetches any missing prices from Yahoo into the price store, runs the strategy and
its benchmarks from the same first day, prints a comparison table and saves every run to
`data/algo/runs.db`.

### Share prices with finance_hub

The price code in `core/` is copied from finance_hub (see `core/VENDORED.md`). Set
`FINANCE_HUB_DATA` to finance_hub's `data` folder and both apps use the same
`investor/prices.db`, so a price is downloaded once.

## How it fits together

| Module | Job |
|---|---|
| `core/prices/` | Yahoo download and the shared SQLite price store (vendored, don't edit here) |
| `algo/data.py` | Builds a panel of total-return prices (close + reinvested dividends), one calendar, short gaps forward-filled, long gaps refused |
| `algo/strategies/` | A strategy maps history up to day t to target weights. `min_variance`, `equal_weight`, `buy_and_hold` |
| `algo/optimize.py` | The models: Ledoit-Wolf covariance, long-only min variance with a weight cap and an L1 turnover penalty (cvxpy) |
| `algo/engine.py` | The only place that trades: decisions at the close of t fill at the close of t+1, costs in bps per side, a no-trade band |
| `algo/metrics.py` | CAGR, volatility, Sharpe, max drawdown, turnover and costs, measured from the first trade |
| `algo/runs.py` | Saves config, git commit, equity, weights and trades per run |
| `configs/*.yaml` | One file per backtest |

### Engine rules worth knowing

- **No look-ahead by construction.** The engine slices history to day t before calling the
  strategy, and fills at the next close. `tests/test_engine.py` checks both.
- **Costs and the band.** An order is placed only when some weight is more than `band` away
  from target; then the whole portfolio moves to target and pays `cost_bps` on traded value.
- **Same start for everyone.** Benchmarks start trading on the main strategy's first
  decision day, so the warm-up year doesn't favour anyone.
- **Long only, no leverage.** Weights below 0 or summing above 1 are refused; anything under 1
  stays in cash at 0 %.

## First strategy: rolling minimum variance

Every day: Ledoit-Wolf covariance of the last 252 daily returns, then

    min  w' S w + lambda * ||w - w_prev||_1    s.t.  sum(w) = 1,  0 <= w <= 0.25

on ten stocks that were already mega caps at the end of 2014 (AAPL, MSFT, AMZN, GOOGL, JPM,
JNJ, XOM, PG, KO, WMT), compared with equal weight (monthly reset) and SPY. Expect lower
volatility and drawdown than equal weight at similar or lower return; a much better
result points to a bug before it points to an edge.

`turnover_penalty` is not tuned yet. Tune it on 2015 to 2020 only and keep 2021 onward as
the out-of-sample check.

## Next steps

1. Mean-variance with a momentum return estimate (same optimizer, adds expected returns).
2. In-sample / out-of-sample split in the report.
3. Risk parity, CVaR (LP) and robust mean-variance (SOCP).
4. A local page to compare saved runs.
