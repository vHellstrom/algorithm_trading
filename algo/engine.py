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

Exits: a ticker whose prices stop (NaN from some day to the end: delisted or
acquired) is sold at its last price on the first day it has none, paying the
usual cost, and is no longer shown to the strategy.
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
    cost_bps_by_ticker: dict[str, float] | None = None  # overrides cost_bps per ticker (e.g. + currency fee)
    band: float = 0.01             # no-trade band, in weight units
    decide_every: int = 1          # trading days between decisions
    first_decision: int | None = None  # row index of the first decision; default = strategy.lookback


@dataclass
class RunResult:
    strategy: str
    equity: pd.Series
    weights: pd.DataFrame          # end-of-day weights after trading
    trades: pd.DataFrame           # one row per (date, ticker) fill; reason = rebalance or exit
    costs: pd.Series               # cost paid per day
    config: EngineConfig = field(default_factory=EngineConfig)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().fillna(0.0)


def _check_only_trailing_nans(prices: pd.DataFrame) -> None:
    for ticker in prices.columns:
        col = prices[ticker]
        last = col.last_valid_index()
        if last is None or col.loc[:last].isna().any():
            raise ValueError(f"prices for {ticker} have gaps; align the panel first (only an exit may end a series early).")


def run(prices: pd.DataFrame, strategy: Strategy, config: EngineConfig | None = None) -> RunResult:
    config = config or EngineConfig()
    _check_only_trailing_nans(prices)
    tickers = list(prices.columns)
    alive_all = prices.notna().to_numpy()
    px = prices.ffill().to_numpy(dtype="float64")
    n_days = len(prices)
    first = config.first_decision if config.first_decision is not None else strategy.lookback
    if first >= n_days - 1:
        raise ValueError(f"Not enough history: first decision at row {first} of {n_days}.")

    units = np.zeros(len(tickers))
    cash = config.initial_capital
    pending: np.ndarray | None = None
    rate = np.array([(config.cost_bps_by_ticker or {}).get(t, config.cost_bps) for t in tickers]) / 10_000

    equity = np.empty(n_days)
    weights = np.zeros((n_days, len(tickers)))
    costs = np.zeros(n_days)
    trade_rows = []

    for t in range(n_days):
        alive = alive_all[t]
        gone = (~alive) & (units != 0)
        if gone.any():
            proceeds = units[gone] * px[t, gone]
            cost = (np.abs(proceeds) * rate[gone]).sum()
            cash += proceeds.sum() - cost
            costs[t] += cost
            for i in np.nonzero(gone)[0]:
                trade_rows.append((prices.index[t], tickers[i], -units[i], px[t, i], abs(units[i] * px[t, i]), "exit"))
            units[gone] = 0.0
        value = cash + units @ px[t]
        if pending is not None:
            pending = np.where(alive, pending, 0.0)
            current_w = units * px[t] / value
            if np.max(np.abs(pending - current_w)) > config.band:
                target_units = pending * value / px[t]
                traded = np.abs(target_units - units) * px[t]
                cost = (traded * rate).sum()
                # Pay the cost out of the portfolio: scale targets so value after cost is invested.
                target_units *= (value - cost) / value
                cash = value - cost - target_units @ px[t]
                for i in np.nonzero(traded > 1e-9)[0]:
                    trade_rows.append((prices.index[t], tickers[i], (target_units[i] - units[i]), px[t, i], traded[i], "rebalance"))
                units = target_units
                costs[t] += cost
                value -= cost
            pending = None
        equity[t] = value
        weights[t] = units * px[t] / value

        if t >= first and (t - first) % config.decide_every == 0 and t < n_days - 1:
            live = [c for c, a in zip(tickers, alive, strict=True) if a]
            history = prices[live].iloc[: t + 1]
            current = pd.Series(weights[t], index=tickers)[live]
            target = strategy.target_weights(history, current).reindex(tickers).fillna(0.0)
            if (target < -1e-9).any() or target.sum() > 1 + 1e-6:
                raise ValueError(f"{strategy.name} returned invalid weights (short or levered): {target.to_dict()}")
            pending = target.to_numpy()

    trades = pd.DataFrame(trade_rows, columns=["date", "ticker", "units", "price", "value", "reason"])
    return RunResult(
        strategy=strategy.name,
        equity=pd.Series(equity, index=prices.index, name=strategy.name),
        weights=pd.DataFrame(weights, index=prices.index, columns=tickers),
        trades=trades,
        costs=pd.Series(costs, index=prices.index),
        config=config,
    )
