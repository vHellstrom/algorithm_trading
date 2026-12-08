import numpy as np
import pandas as pd
import pytest

from algo.engine import EngineConfig, run
from algo.optimize import min_variance, risk_contributions, risk_parity
from algo.strategies import RiskParity

from .conftest import make_prices


def test_two_assets_are_inverse_volatility_whatever_the_correlation():
    for rho in (-0.5, 0.0, 0.7):
        s1, s2 = 0.1, 0.3
        cov = pd.DataFrame([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]], index=["a", "b"], columns=["a", "b"])
        w = risk_parity(cov)
        assert w["a"] == pytest.approx(s2 / (s1 + s2), abs=1e-5)


def test_contributions_are_equal_on_a_random_matrix():
    rng = np.random.default_rng(9)
    a = rng.normal(size=(8, 8))
    cov = pd.DataFrame(a @ a.T / 8 + np.eye(8) * 0.01, index=list("abcdefgh"), columns=list("abcdefgh"))
    w = risk_parity(cov)
    assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    assert risk_contributions(w, cov).to_numpy() == pytest.approx(np.full(8, 1 / 8), abs=1e-4)


def test_identical_uncorrelated_assets_get_equal_weight():
    cov = pd.DataFrame(np.eye(4) * 0.04, index=list("abcd"), columns=list("abcd"))
    assert risk_parity(cov).to_numpy() == pytest.approx([0.25] * 4, abs=1e-6)


def test_sits_between_equal_weight_and_min_variance():
    cov = pd.DataFrame(np.diag([0.01, 0.04, 0.09, 0.16]), index=list("abcd"), columns=list("abcd"))
    rp, mv = risk_parity(cov), min_variance(cov)
    variance = lambda w: float(w @ cov.to_numpy() @ w)  # noqa: E731
    ew = np.full(4, 0.25)
    assert variance(mv.to_numpy()) < variance(rp.to_numpy()) < variance(ew)


def test_strategy_runs_in_the_engine_and_trades_rarely():
    prices = make_prices(n_days=400, n_assets=5, vols=[0.01, 0.012, 0.015, 0.02, 0.025], seed=2)
    res = run(prices, RiskParity(lookback=120), EngineConfig(cost_bps=10, band=0.01))
    final = res.weights.iloc[-1]
    # Lower volatility, more weight (Ledoit-Wolf shrinkage and drift can swap close neighbours).
    assert final["A0"] + final["A1"] > final["A3"] + final["A4"]
    assert final["A4"] == final.min()
    # The no-trade band absorbs most of the daily changes: trades on well under half the 280 decision days.
    assert res.trades["date"].nunique() < 100
