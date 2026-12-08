import numpy as np
import pandas as pd
import pytest

from algo.__main__ import build_strategy
from algo.engine import EngineConfig, run
from algo.optimize import cost_penalty, max_sharpe, min_variance, momentum_mu
from algo.strategies import MaxSharpe, MinVariance

from .conftest import make_prices

COV = pd.DataFrame([[0.04, 0.006], [0.006, 0.09]], index=["a", "b"], columns=["a", "b"])


def sharpe(w, mu, cov):
    return float(w @ mu) / float(np.sqrt(w @ cov @ w))


def test_cost_penalty_amortises_over_holding_period():
    assert cost_penalty(0.001, 63) == pytest.approx(0.004)
    assert cost_penalty(0.001, 252) == pytest.approx(0.001)
    with pytest.raises(ValueError):
        cost_penalty(0.001, 0)


def test_momentum_mu_skips_recent_days_and_shrinks():
    rets = pd.DataFrame({"x": [0.001] * 231 + [-0.05] * 21, "y": [0.0] * 252})
    full = momentum_mu(rets, skip_days=21, shrinkage=0.0)
    assert full["x"] == pytest.approx(0.252)
    half = momentum_mu(rets, skip_days=21, shrinkage=0.5)
    assert half["x"] - half["y"] == pytest.approx(0.126)


def test_tangency_matches_closed_form():
    mu = pd.Series({"a": 0.08, "b": 0.10})
    w = max_sharpe(mu, COV)
    raw = np.linalg.solve(COV.to_numpy(), mu.to_numpy())
    expected = raw / raw.sum()
    assert w.to_numpy() == pytest.approx(expected, abs=1e-5)


def test_tangency_beats_min_variance_and_equal_weight_on_sharpe():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(5, 5))
    cov = pd.DataFrame(a @ a.T / 20 + np.eye(5) * 0.02, index=list("abcde"), columns=list("abcde"))
    mu = pd.Series([0.05, 0.07, 0.03, 0.09, 0.06], index=cov.index)
    ms = max_sharpe(mu, cov, max_weight=0.5)
    assert ms.max() <= 0.5 + 1e-6 and ms.min() >= -1e-9
    for other in (min_variance(cov, max_weight=0.5), pd.Series(0.2, index=cov.index)):
        assert sharpe(ms, mu, cov) >= sharpe(other, mu, cov) - 1e-6


def test_no_positive_expected_return_falls_back_to_min_variance():
    mu = pd.Series({"a": -0.02, "b": -0.01})
    assert max_sharpe(mu, COV).to_numpy() == pytest.approx(min_variance(COV).to_numpy(), abs=1e-6)


def test_penalty_zero_gives_tangency_and_large_penalty_stays_put():
    mu = pd.Series({"a": 0.08, "b": 0.10})
    prev = pd.Series({"a": 0.5, "b": 0.5})
    tangency = max_sharpe(mu, COV)
    assert max_sharpe(mu, COV, prev=prev, turnover_penalty=0.0).to_numpy() == pytest.approx(tangency.to_numpy(), abs=1e-5)
    sticky = max_sharpe(mu, COV, prev=prev, turnover_penalty=10.0)
    assert sticky.to_numpy() == pytest.approx(prev.to_numpy(), abs=1e-4)
    some = max_sharpe(mu, COV, prev=prev, turnover_penalty=0.01)
    assert abs(some["a"] - 0.5) < abs(tangency["a"] - 0.5)


def test_config_cost_flows_into_strategy_penalty():
    s = build_strategy({"type": "max_sharpe", "holding_days": 63}, trading_cost=0.001)
    assert s.trading_cost == 0.001 and s.penalty == pytest.approx(0.004)
    own = build_strategy({"type": "min_variance", "trading_cost": 0.002}, trading_cost=0.001)
    assert own.trading_cost == 0.002
    override = MinVariance(turnover_penalty=0.0)
    assert override.penalty == 0.0
    # Benchmarks have no cost field and are built unchanged.
    assert build_strategy({"type": "equal_weight"}, trading_cost=0.001).name == "equal_weight"


def test_penalty_cuts_turnover_in_a_backtest():
    prices = make_prices(n_days=500, n_assets=5, vols=[0.01, 0.012, 0.014, 0.016, 0.018], seed=11)
    cfg = EngineConfig(cost_bps=10, band=0.0, first_decision=150)
    free = run(prices, MaxSharpe(lookback=150, max_weight=0.5, turnover_penalty=0.0), cfg)
    paid = run(prices, MaxSharpe(lookback=150, max_weight=0.5, trading_cost=0.001, holding_days=21), cfg)
    assert paid.costs.sum() < free.costs.sum()


def test_capped_box_with_no_positive_portfolio_falls_back():
    # Only one asset has a positive expected return, but the cap forces 50 % into a loser.
    cov = pd.DataFrame(np.diag([0.04, 0.04]), index=["a", "b"], columns=["a", "b"])
    mu = pd.Series({"a": 0.02, "b": -0.05})
    w = max_sharpe(mu, cov, max_weight=0.5)
    assert w.to_numpy() == pytest.approx([0.5, 0.5], abs=1e-6)
