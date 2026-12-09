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


def cost_penalty(trading_cost: float, holding_days: float) -> float:
    """
    Turn a per-trade cost into an annual penalty per unit of turnover.

    Paying `trading_cost` (0.001 = 0.1 % of traded value) on a position you hold
    for `holding_days` costs about trading_cost * 252 / holding_days a year. That
    puts the penalty in the same annual units as expected return and variance.
    """
    if holding_days <= 0:
        raise ValueError("holding_days must be positive")
    return trading_cost * TRADING_DAYS / holding_days


def momentum_mu(history_returns: pd.DataFrame, skip_days: int = 21, shrinkage: float = 0.5) -> pd.Series:
    """
    Expected annual returns from 12-1 momentum: the mean daily return over the window,
    leaving out the last `skip_days` (short-term reversal), shrunk toward the
    cross-sectional average. Sample means are the noisiest input in portfolio
    optimization; shrinkage of 0.5 halves every name's distance from the average.
    """
    window = history_returns.iloc[:-skip_days] if skip_days else history_returns
    mu = window.mean() * TRADING_DAYS
    return (1 - shrinkage) * mu + shrinkage * mu.mean()


PERIODS_PER_YEAR = {"daily": TRADING_DAYS, "weekly": 52}


def estimation_returns(history: pd.DataFrame, lookback: int, freq: str = "daily") -> pd.DataFrame:
    """
    Returns over the last `lookback` trading days, daily or weekly (Friday to Friday).

    Weekly returns fix the closing-time problem in a mixed universe: Stockholm closes
    at 17:30 CET, New York at 22:00 CET, so a US move after the Nordic close shows up
    in Nordic prices a day later. Daily returns then understate the correlation
    between the markets; over a week the lag mostly washes out.
    """
    window = history.iloc[-(lookback + 1):]
    if freq == "daily":
        return window.pct_change().iloc[1:]
    if freq == "weekly":
        weekly = window.resample("W-FRI").last()
        return weekly.pct_change().iloc[1:].dropna(how="all")
    raise ValueError(f"return_freq must be daily or weekly, not {freq!r}")


def ledoit_wolf_cov(returns: pd.DataFrame, annualise: bool = True, periods_per_year: int = TRADING_DAYS) -> pd.DataFrame:
    """
    Ledoit-Wolf shrinkage of the sample covariance toward a scaled identity.
    The raw sample matrix of a short window is noisy, and a minimum-variance
    optimizer piles into exactly the directions where the noise looks like low risk.
    """
    clean = returns.dropna()
    cov = LedoitWolf().fit(clean.to_numpy()).covariance_
    if annualise:
        cov = cov * periods_per_year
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
    weights = np.clip(_solve(problem, w), 0, None)
    return pd.Series(weights / weights.sum(), index=cov.index)


def _solve(problem: cp.Problem, w: cp.Variable) -> np.ndarray:
    problem.solve(solver=cp.CLARABEL)
    if w.value is None or problem.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"Optimizer failed: {problem.status}")
    return w.value


def _best_capped_return(excess: np.ndarray, max_weight: float) -> float:
    """Highest excess return a fully invested portfolio can reach under 0 <= w <= max_weight: fill the best first."""
    best, left = 0.0, 1.0
    for r in np.sort(excess)[::-1]:
        take = min(max_weight, left)
        best += take * r
        left -= take
        if left <= 1e-12:
            break
    return best


def max_sharpe(
    mu: pd.Series,
    cov: pd.DataFrame,
    prev: pd.Series | None = None,
    max_weight: float = 1.0,
    turnover_penalty: float = 0.0,
    risk_free: float = 0.0,
) -> pd.Series:
    """
    Long-only tangency portfolio, with an optional turnover penalty.

    Step 1 is the classic convex reformulation (Cornuejols & Tutuncu): with
    y = kappa * w,

        min  y' S y   s.t.  (mu - rf)' y = 1,  sum(y) = kappa,  0 <= y <= max_weight * kappa

    and w = y / kappa. Sharpe is not convex in w, so a turnover term can't be
    added there. Step 2 switches to mean-variance utility with the risk aversion
    gamma = mu'w* / w*'S w* at which the utility peaks exactly at the tangency
    portfolio w*, and subtracts the cost:

        max  mu' w - gamma/2 * w' S w - lambda * ||w - w_prev||_1   s.t. the same box

    With lambda = 0 step 2 gives back w*. The quadratic term keeps the solution
    moving smoothly as mu changes, where a linear objective would jump between
    corners of the box on every small change in the estimate. If no asset has an
    expected return above rf, there is no long-only tangency portfolio and the
    function falls back to minimum variance. With a weight cap, "no portfolio
    allowed by the box has an expected return above rf" is the test.
    """
    n = len(cov)
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"max_weight {max_weight} is infeasible for {n} assets.")
    mu = mu.reindex(cov.index)
    excess = mu.to_numpy() - risk_free
    sigma = cov.to_numpy()
    sigma = (sigma + sigma.T) / 2
    if _best_capped_return(excess, max_weight) <= 1e-12:
        return min_variance(cov, prev=prev, max_weight=max_weight, turnover_penalty=turnover_penalty)

    y, kappa = cp.Variable(n), cp.Variable()
    tangency = _solve(
        cp.Problem(
            cp.Minimize(cp.quad_form(y, cp.psd_wrap(sigma))),
            [excess @ y == 1, cp.sum(y) == kappa, y >= 0, y <= max_weight * kappa, kappa >= 0],
        ),
        y,
    )
    w_star = np.clip(tangency, 0, None)
    w_star = w_star / w_star.sum()
    if turnover_penalty <= 0 or prev is None:
        return pd.Series(w_star, index=cov.index)

    # Risk aversion at which mean-variance utility peaks exactly at the tangency portfolio.
    gamma = float(excess @ w_star) / float(w_star @ sigma @ w_star)
    w_prev = prev.reindex(cov.index).fillna(0.0).to_numpy()
    w = cp.Variable(n)
    weights = _solve(
        cp.Problem(
            cp.Maximize(excess @ w - gamma / 2 * cp.quad_form(w, cp.psd_wrap(sigma)) - turnover_penalty * cp.norm1(w - w_prev)),
            [cp.sum(w) == 1, w >= 0, w <= max_weight],
        ),
        w,
    )
    weights = np.clip(weights, 0, None)
    return pd.Series(weights / weights.sum(), index=cov.index)


def risk_parity(cov: pd.DataFrame) -> pd.Series:
    """
    Equal risk contribution: every asset adds the same amount to portfolio variance,
    w_i * (S w)_i = w' S w / n for all i.

    Solved through the convex problem of Spinu (2013) / Maillard, Roncalli and
    Teiletche (2010):

        min  1/2 y' S y - (1/n) * sum(log y_i),   y > 0

    whose first-order condition y_i * (S y)_i = 1/n is the equal-contribution
    condition; w = y / sum(y). The solution is unique and long-only, needs no return
    estimate, and for two assets reduces to weights proportional to 1/volatility.
    A weight cap has no place here: it would break the equal contributions.
    """
    n = len(cov)
    sigma = cov.to_numpy()
    sigma = (sigma + sigma.T) / 2
    y = cp.Variable(n, pos=True)
    problem = cp.Problem(cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(sigma)) - cp.sum(cp.log(y)) / n))
    y_val = _solve(problem, y)
    return pd.Series(y_val / y_val.sum(), index=cov.index)


def risk_contributions(weights: pd.Series, cov: pd.DataFrame) -> pd.Series:
    """Each asset's share of portfolio variance (sums to 1)."""
    w = weights.reindex(cov.index).to_numpy()
    contrib = w * (cov.to_numpy() @ w)
    return pd.Series(contrib / contrib.sum(), index=cov.index)


def implied_returns(cov: pd.DataFrame, weights: pd.Series, risk_aversion: float) -> pd.Series:
    """
    Reverse optimization: the expected returns under which `weights` is the
    mean-variance optimum for an investor with this risk aversion, pi = delta * S w.
    Black-Litterman's prior.
    """
    w = weights.reindex(cov.index).fillna(0.0).to_numpy()
    return pd.Series(risk_aversion * cov.to_numpy() @ w, index=cov.index)


def black_litterman(
    prior: pd.Series,
    cov: pd.DataFrame,
    views: pd.Series,
    confidence: float = 1.0,
    tau: float = 0.05,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Posterior expected returns and covariance (Black & Litterman 1992, in the form of
    He & Litterman 1999) for one absolute view per asset, P = I:

        mu  = [(tau S)^-1 + Omega^-1]^-1 [(tau S)^-1 pi + Omega^-1 q]
        S_post = S + [(tau S)^-1 + Omega^-1]^-1

    with view uncertainty Omega = diag(tau S) / confidence. Confidence 1 trusts each
    view as much as the prior on that asset; 0 ignores the views (mu = pi), a large
    value follows them. Because Omega is scaled by each asset's own variance, a
    volatile stock needs a stronger signal to move as far.
    """
    idx = cov.index
    sigma = cov.to_numpy()
    sigma = (sigma + sigma.T) / 2
    pi = prior.reindex(idx).to_numpy()
    q = views.reindex(idx).to_numpy()
    prior_prec = np.linalg.inv(tau * sigma)
    if confidence <= 0:
        post_cov = tau * sigma
        mu = pi
    else:
        omega_inv = np.diag(confidence / (tau * np.diag(sigma)))
        post_cov = np.linalg.inv(prior_prec + omega_inv)
        mu = post_cov @ (prior_prec @ pi + omega_inv @ q)
    return pd.Series(mu, index=idx), pd.DataFrame(sigma + post_cov, index=idx, columns=idx)


def mean_variance(
    mu: pd.Series,
    cov: pd.DataFrame,
    risk_aversion: float,
    prev: pd.Series | None = None,
    max_weight: float = 1.0,
    turnover_penalty: float = 0.0,
) -> pd.Series:
    """
    Long-only, fully invested mean-variance utility with an L1 turnover penalty:

        max  mu' w - delta/2 * w' S w - lambda * ||w - w_prev||_1
        s.t. sum(w) = 1, 0 <= w_i <= max_weight
    """
    n = len(cov)
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"max_weight {max_weight} is infeasible for {n} assets.")
    sigma = cov.to_numpy()
    sigma = (sigma + sigma.T) / 2
    w = cp.Variable(n)
    objective = mu.reindex(cov.index).to_numpy() @ w - risk_aversion / 2 * cp.quad_form(w, cp.psd_wrap(sigma))
    if turnover_penalty > 0 and prev is not None:
        objective = objective - turnover_penalty * cp.norm1(w - prev.reindex(cov.index).fillna(0.0).to_numpy())
    weights = np.clip(_solve(cp.Problem(cp.Maximize(objective), [cp.sum(w) == 1, w >= 0, w <= max_weight]), w), 0, None)
    return pd.Series(weights / weights.sum(), index=cov.index)
