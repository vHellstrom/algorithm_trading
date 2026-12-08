"""
Portfolio optimization models. Each function takes estimates and returns weights;
none of them knows about dates or the engine.
"""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

TRADING_DAYS = 252


def ledoit_wolf_cov(returns: pd.DataFrame, annualise: bool = True) -> pd.DataFrame:
    """
    Ledoit-Wolf shrinkage of the sample covariance toward a scaled identity.
    The raw sample matrix of a short window is noisy, and a minimum-variance
    optimizer piles into exactly the directions where the noise looks like low risk.
    """
    clean = returns.dropna()
    cov = LedoitWolf().fit(clean.to_numpy()).covariance_
    if annualise:
        cov = cov * TRADING_DAYS
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def min_variance(
    cov: pd.DataFrame,
    prev: pd.Series | None = None,
    max_weight: float = 1.0,
    turnover_penalty: float = 0.0,
) -> pd.Series:
    """
    Long-only, fully invested minimum variance with an L1 turnover penalty:

        min  w' S w + lambda * ||w - w_prev||_1
        s.t. sum(w) = 1, 0 <= w_i <= max_weight

    The L1 term is the convex stand-in for proportional trading costs: with it,
    small changes in the estimate stop moving the portfolio.
    """
    n = len(cov)
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"max_weight {max_weight} is infeasible for {n} assets.")
    sigma = cov.to_numpy()
    sigma = (sigma + sigma.T) / 2
    w = cp.Variable(n)
    objective = cp.quad_form(w, cp.psd_wrap(sigma))
    if turnover_penalty > 0 and prev is not None:
        w_prev = prev.reindex(cov.index).fillna(0.0).to_numpy()
        objective = objective + turnover_penalty * cp.norm1(w - w_prev)
    problem = cp.Problem(cp.Minimize(objective), [cp.sum(w) == 1, w >= 0, w <= max_weight])
    problem.solve(solver=cp.CLARABEL)
    if w.value is None or problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Optimizer failed: {problem.status}")
    weights = np.clip(w.value, 0, None)
    return pd.Series(weights / weights.sum(), index=cov.index)
