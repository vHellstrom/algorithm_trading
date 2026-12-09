"""Rolling Black-Litterman: 1/N as the prior, momentum as the views, mean-variance on the posterior."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from algo.optimize import (
    PERIODS_PER_YEAR,
    black_litterman,
    cost_penalty,
    estimation_returns,
    implied_returns,
    ledoit_wolf_cov,
    mean_variance,
    momentum_mu,
)


@dataclass
class BlackLitterman:
    """
    Prior: the returns that make equal weight optimal (pi = delta * S * 1/N). The
    textbook prior uses market-cap weights; there is no point-in-time market-cap
    history here, and 1/N is the portfolio to beat, so the model starts from it.
    With `view_confidence` 0 the optimizer returns exactly 1/N (when the cap allows it).

    Views: 12-1 momentum, one absolute view per stock, unshrunk by default because
    Black-Litterman already pulls every view toward the prior. Optimizer:
    mean-variance on the posterior mean and covariance, with the same turnover
    penalty as max_sharpe. The risk aversion there is delta / (1 + tau): with no
    views the posterior covariance is (1 + tau) S, and this keeps the no-view
    answer at exactly 1/N instead of tilting it toward minimum variance.
    """

    lookback: int = 252
    return_freq: str = "daily"   # "weekly" for a universe that spans time zones (see optimize.estimation_returns)
    max_weight: float = 0.25
    trading_cost: float = 0.001
    holding_days: float = 1
    risk_aversion: float = 2.5   # delta; the usual market-implied value
    tau: float = 0.05
    view_confidence: float = 1.0
    mu_skip_days: int = 21
    mu_shrinkage: float = 0.0
    turnover_penalty: float | None = None
    name: str = "black_litterman"

    @property
    def penalty(self) -> float:
        if self.turnover_penalty is not None:
            return self.turnover_penalty
        return cost_penalty(self.trading_cost, self.holding_days)

    def target_weights(self, history: pd.DataFrame, current: pd.Series) -> pd.Series:
        returns = history.iloc[-(self.lookback + 1):].pct_change().iloc[1:]
        cov = ledoit_wolf_cov(estimation_returns(history, self.lookback, self.return_freq),
                              periods_per_year=PERIODS_PER_YEAR[self.return_freq])
        equal = pd.Series(1.0 / len(cov), index=cov.index)
        prior = implied_returns(cov, equal, self.risk_aversion)
        views = momentum_mu(returns, skip_days=self.mu_skip_days, shrinkage=self.mu_shrinkage)
        mu, post_cov = black_litterman(prior, cov, views, confidence=self.view_confidence, tau=self.tau)
        prev = current if current.sum() > 0 else None
        return mean_variance(mu, post_cov, self.risk_aversion / (1 + self.tau), prev=prev,
                             max_weight=self.max_weight, turnover_penalty=self.penalty)
