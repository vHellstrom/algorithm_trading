"""Benchmarks: equal weight (1/N) and buy-and-hold of one ticker."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class EqualWeight:
    """1/N, reset every `rebalance_days` trading days. The bar most optimizers fail to clear."""

    rebalance_days: int = 21
    lookback: int = 1
    name: str = "equal_weight"

    def __post_init__(self):
        self._calls = 0

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        self._calls += 1
        if current.sum() > 0 and (self._calls - 1) % self.rebalance_days:
            return current
        return pd.Series(1.0 / history.shape[1], index=history.columns)


@dataclass
class BuyAndHold:
    """Everything in one ticker, bought once (a benchmark such as SPY)."""

    ticker: str = "SPY"
    lookback: int = 1
    name: str = "buy_and_hold"

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        if current.sum() > 0:
            return current
        return pd.Series(1.0, index=[self.ticker]).reindex(history.columns).fillna(0.0)
