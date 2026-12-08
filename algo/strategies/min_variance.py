"""Rolling long-only minimum variance on a Ledoit-Wolf covariance, re-solved every day."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from algo.optimize import ledoit_wolf_cov, min_variance


@dataclass
class MinVariance:
    lookback: int = 252
    max_weight: float = 0.25
    turnover_penalty: float = 0.001
    name: str = "min_variance"

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        returns = history.iloc[-(self.lookback + 1):].pct_change().iloc[1:]
        cov = ledoit_wolf_cov(returns)
        prev = current if current.sum() > 0 else None
        return min_variance(cov, prev=prev, max_weight=self.max_weight, turnover_penalty=self.turnover_penalty)
