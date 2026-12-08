"""Rolling long-only maximum Sharpe ratio (tangency) portfolio with a trading-cost penalty."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from algo.optimize import (
    PERIODS_PER_YEAR,
    cost_penalty,
    estimation_returns,
    ledoit_wolf_cov,
    max_sharpe,
    momentum_mu,
)


@dataclass
class MaxSharpe:
    """
    Expected returns: 12-1 momentum shrunk toward the average (optimize.momentum_mu).
    Covariance: Ledoit-Wolf over the same window. Penalty: trading cost amortised
    over `holding_days`, in annual return units, so it trades expected return
    against cost one for one.

    `holding_days` defaults to 1, the decision interval: the portfolio is re-decided
    every day, so a trade has to pay for itself in expected return before the next
    decision. The momentum estimate moves by about 2 to 3 % a year from one day to
    the next on noise alone; with 63 days (penalty 0.004) that noise alone drove
    turnover to about 600 % a year on synthetic data, against 17 % with 1 day.
    """

    lookback: int = 252
    return_freq: str = "daily"   # "weekly" for a universe that spans time zones (see optimize.estimation_returns)
    max_weight: float = 0.25
    trading_cost: float = 0.001
    holding_days: float = 1
    mu_skip_days: int = 21
    mu_shrinkage: float = 0.5
    risk_free: float = 0.0
    turnover_penalty: float | None = None
    name: str = "max_sharpe"

    @property
    def penalty(self) -> float:
        if self.turnover_penalty is not None:
            return self.turnover_penalty
        return cost_penalty(self.trading_cost, self.holding_days)

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        returns = history.iloc[-(self.lookback + 1):].pct_change().iloc[1:]
        cov = ledoit_wolf_cov(estimation_returns(history, self.lookback, self.return_freq),
                              periods_per_year=PERIODS_PER_YEAR[self.return_freq])
        mu = momentum_mu(returns, skip_days=self.mu_skip_days, shrinkage=self.mu_shrinkage)
        prev = current if current.sum() > 0 else None
        return max_sharpe(mu, cov, prev=prev, max_weight=self.max_weight,
                          turnover_penalty=self.penalty, risk_free=self.risk_free)
