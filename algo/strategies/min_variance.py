"""Rolling long-only minimum variance on a Ledoit-Wolf covariance, re-solved every day."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from algo.optimize import (
    PERIODS_PER_YEAR,
    cost_penalty,
    estimation_returns,
    ledoit_wolf_cov,
    min_variance,
)


@dataclass
class MinVariance:
    """
    Objective: annual variance + lambda * turnover, with lambda from the trading cost
    (see optimize.cost_penalty). `turnover_penalty` overrides lambda directly.
    `trading_cost` defaults to the engine's cost when run from a config.
    """

    lookback: int = 252
    return_freq: str = "daily"   # "weekly" for a universe that spans time zones (see optimize.estimation_returns)
    max_weight: float = 0.25
    trading_cost: float = 0.001
    holding_days: float = 63
    turnover_penalty: float | None = None
    name: str = "min_variance"

    @property
    def penalty(self) -> float:
        if self.turnover_penalty is not None:
            return self.turnover_penalty
        return cost_penalty(self.trading_cost, self.holding_days)

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        cov = ledoit_wolf_cov(estimation_returns(history, self.lookback, self.return_freq),
                              periods_per_year=PERIODS_PER_YEAR[self.return_freq])
        prev = current if current.sum() > 0 else None
        return min_variance(cov, prev=prev, max_weight=self.max_weight, turnover_penalty=self.penalty)
