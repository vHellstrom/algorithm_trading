"""
The daily engine. Strategies only output target weights; this module owns
holdings, fills and costs, so every strategy is simulated the same way.

Day order, for each trading day t:
  1. Mark holdings to the close of t.
  2. Fill the order decided at the close of t-1, at the close of t, and pay costs.
     (A signal is seen on a close and traded at the next one, as in finance_hub.)
  3. Record value and weights.
  4. If t is a decision day, ask the strategy for targets using history up to t.

The no-trade band: an order is placed only if some weight is more than `band`
away from its target. When it is, the whole portfolio is moved to target.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from algo.strategies import Strategy


@dataclass
class EngineConfig:
    initial_capital: float = 100_000.0
    cost_bps: float = 10.0         # per side, on traded value (0.1 %)
    band: float = 0.01             # no-trade band, in weight units
    decide_every: int = 1          # trading days between decisions
    first_decision: int | None = None  # row index of the first decision; default = strategy.lookback


@dataclass
class RunResult:
    strategy: str
    equity: pd.Series
    weights: pd.DataFrame          # end-of-day weights after trading
    trades: pd.DataFrame           # one row per (date, ticker) fill
    costs: pd.Series               # cost paid per day
    config: EngineConfig = field(default_factory=EngineConfig)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().fillna(0.0)


def run(prices: pd.DataFrame, strategy: Strategy, config: EngineConfig | None = None) -> RunResult:
    config = config or EngineConfig()
    if prices.isna().any().any():
        raise ValueError("prices contain NaN; align the panel first.")
    tickers = list(prices.columns)
    px = prices.to_numpy(dtype="float64")
    n_days = len(prices)
    first = config.first_decision if config.first_decision is not None else strategy.lookback
    if first >= n_days - 1:
        raise ValueError(f"Not enough history: first decision at row {first} of {n_days}.")

    units = np.zeros(len(tickers))
    cash = config.initial_capital
    pending: np.ndarray | None = None
    rate = config.cost_bps / 10_000

    equity = np.empty(n_days)
    weights = np.zeros((n_days, len(tickers)))
    costs = np.zeros(n_days)
    trade_rows = []

    for t in range(n_days):
        value = cash + units @ px[t]
        if pending is not None:
            current_w = units * px[t] / value
            if np.max(np.abs(pending - current_w)) > config.band:
                target_units = pending * value / px[t]
                traded = np.abs(target_units - units) * px[t]
                cost = traded.sum() * rate
                # Pay the cost out of the portfolio: scale targets so value after cost is invested.
                target_units *= (value - cost) / value
                cash = value - cost - target_units @ px[t]
                for i in np.nonzero(traded > 1e-9)[0]:
                    trade_rows.append((prices.index[t], tickers[i], (target_units[i] - units[i]), px[t, i], traded[i]))
                units = target_units
                costs[t] = cost
                value -= cost
            pending = None
        equity[t] = value
        weights[t] = units * px[t] / value

        if t >= first and (t - first) % config.decide_every == 0 and t < n_days - 1:
            history = prices.iloc[: t + 1]
            current = pd.Series(weights[t], index=tickers)
            target = strategy.target_weights(history, current).reindex(tickers).fillna(0.0)
            if (target < -1e-9).any() or target.sum() > 1 + 1e-6:
                raise ValueError(f"{strategy.name} returned invalid weights (short or levered): {target.to_dict()}")
            pending = target.to_numpy()

    trades = pd.DataFrame(trade_rows, columns=["date", "ticker", "units", "price", "value"])
    return RunResult(
        strategy=strategy.name,
        equity=pd.Series(equity, index=prices.index, name=strategy.name),
        weights=pd.DataFrame(weights, index=prices.index, columns=tickers),
        trades=trades,
        costs=pd.Series(costs, index=prices.index),
        config=config,
    )
