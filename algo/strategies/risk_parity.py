"""Rolling equal-risk-contribution portfolio on a Ledoit-Wolf covariance."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from algo.optimize import ledoit_wolf_cov, risk_parity


@dataclass
class RiskParity:
    """
    Sits between equal weight (equal capital) and minimum variance (least total
    risk): each stock contributes the same share of portfolio risk. It has a unique
    solution that moves only as fast as the covariance estimate, so it needs no
    turnover penalty; the engine's no-trade band absorbs the small daily changes.
    """

    lookback: int = 252
    name: str = "risk_parity"

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        returns = history.iloc[-(self.lookback + 1):].pct_change().iloc[1:]
        return risk_parity(ledoit_wolf_cov(returns))
