import numpy as np
import pandas as pd
import pytest

from algo.engine import EngineConfig, run
from algo.optimize import black_litterman, implied_returns, mean_variance
from algo.strategies import REGISTRY, BlackLitterman

from .conftest import make_prices

IDX = ["a", "b", "c"]
COV = pd.DataFrame([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]], index=IDX, columns=IDX)
EQUAL = pd.Series(1 / 3, index=IDX)


def test_implied_returns_make_the_weights_optimal():
    pi = implied_returns(COV, EQUAL, 2.5)
    assert pi.to_numpy() == pytest.approx(2.5 * COV.to_numpy() @ EQUAL.to_numpy())
    w = mean_variance(pi, COV, 2.5)
    assert w.to_numpy() == pytest.approx(EQUAL.to_numpy(), abs=1e-5)


def test_posterior_without_views_is_the_prior():
    pi = implied_returns(COV, EQUAL, 2.5)
    views = pd.Series([0.5, -0.3, 0.1], index=IDX)
    mu, post = black_litterman(pi, COV, views, confidence=0.0, tau=0.05)
    assert mu.to_numpy() == pytest.approx(pi.to_numpy())
    assert post.to_numpy() == pytest.approx(1.05 * COV.to_numpy())


def test_posterior_blends_prior_and_views_by_confidence():
    diag = pd.DataFrame(np.diag([0.04, 0.09, 0.16]), index=IDX, columns=IDX)
    pi = pd.Series([0.05, 0.06, 0.07], index=IDX)
    q = pd.Series([0.20, -0.10, 0.0], index=IDX)
    for c in (0.5, 1.0, 4.0):
        mu, _ = black_litterman(pi, diag, q, confidence=c)
        # Uncorrelated assets: each posterior is (pi + c q) / (1 + c).
        assert mu.to_numpy() == pytest.approx(((pi + c * q) / (1 + c)).to_numpy())
    mu, _ = black_litterman(pi, COV, q, confidence=1e6)
    assert mu.to_numpy() == pytest.approx(q.to_numpy(), abs=1e-4)


def test_strategy_without_views_holds_equal_weight():
    prices = make_prices(n_days=300, n_assets=4)
    s = BlackLitterman(lookback=120, view_confidence=0.0, max_weight=0.5)
    w = s.target_weights(prices, pd.Series(0.0, index=prices.columns))
    assert w.to_numpy() == pytest.approx(np.full(4, 0.25), abs=1e-4)


def test_strategy_tilts_toward_strong_momentum_and_more_with_confidence():
    prices = make_prices(n_days=300, n_assets=4, vols=[0.01] * 4, seed=1)
    prices["A0"] = prices["A0"] * np.exp(np.linspace(0, 0.6, len(prices)))  # strong steady trend
    empty = pd.Series(0.0, index=prices.columns)
    low = BlackLitterman(lookback=252, view_confidence=0.25, max_weight=0.6).target_weights(prices, empty)
    high = BlackLitterman(lookback=252, view_confidence=4.0, max_weight=0.6).target_weights(prices, empty)
    assert low["A0"] > 0.25 and high["A0"] > low["A0"]
    assert high.sum() == pytest.approx(1.0) and (high >= -1e-9).all() and (high <= 0.6 + 1e-6).all()


def test_runs_in_engine_and_registry():
    prices = make_prices(n_days=260, n_assets=4)
    assert REGISTRY["black_litterman"] is BlackLitterman
    result = run(prices, BlackLitterman(lookback=120, max_weight=0.5), EngineConfig())
    assert result.equity.iloc[-1] > 0 and len(result.trades) > 0
