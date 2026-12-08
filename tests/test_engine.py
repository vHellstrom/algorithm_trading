import numpy as np
import pandas as pd
import pytest

from algo.engine import EngineConfig, run
from algo.strategies import BuyAndHold, EqualWeight, MinVariance

from .conftest import make_prices


def test_constant_prices_lose_only_costs():
    prices = pd.DataFrame(100.0, index=pd.bdate_range("2020-01-01", periods=50), columns=["a", "b"])
    res = run(prices, EqualWeight(rebalance_days=1), EngineConfig(cost_bps=10, first_decision=0))
    # One buy of the whole portfolio at 10 bps, then nothing drifts so nothing trades.
    assert res.equity.iloc[-1] == pytest.approx(100_000 * (1 - 0.001), rel=1e-6)
    assert res.trades["date"].nunique() == 1


def test_buy_and_hold_tracks_the_price():
    prices = make_prices(n_assets=2)
    res = run(prices, BuyAndHold(ticker="A1"), EngineConfig(cost_bps=0, first_decision=10))
    first_fill = prices.index[11]
    growth = prices["A1"].iloc[-1] / prices.loc[first_fill, "A1"]
    assert res.equity.iloc[-1] == pytest.approx(100_000 * growth, rel=1e-9)
    assert (res.equity.iloc[:12] == 100_000).all()


def test_fill_happens_at_next_close_not_decision_close():
    idx = pd.bdate_range("2020-01-01", periods=5)
    # A jumps 50% on day 3. A strategy deciding on day 2 must buy at day 3's close (after the jump).
    prices = pd.DataFrame({"A": [100, 100, 100, 150, 150.0]}, index=idx)
    res = run(prices, BuyAndHold(ticker="A"), EngineConfig(cost_bps=0, first_decision=2))
    assert res.trades.iloc[0]["date"] == idx[3]
    assert res.trades.iloc[0]["price"] == 150
    assert res.equity.iloc[-1] == pytest.approx(100_000)


class Spy:
    """Records the last date of every history it is shown."""

    name, lookback = "spy", 1

    def __init__(self):
        self.seen = []

    def target_weights(self, history, current):
        self.seen.append(history.index[-1])
        return pd.Series(1 / history.shape[1], index=history.columns)


def test_strategy_never_sees_the_future():
    prices = make_prices(n_days=30)
    spy = Spy()
    run(prices, spy, EngineConfig(first_decision=5))
    assert spy.seen == list(prices.index[5:-1])


def test_band_suppresses_small_rebalances():
    prices = make_prices(n_days=300, seed=3)
    tight = run(prices, EqualWeight(rebalance_days=1), EngineConfig(band=0.0, first_decision=0))
    loose = run(prices, EqualWeight(rebalance_days=1), EngineConfig(band=0.05, first_decision=0))
    assert loose.trades["date"].nunique() < tight.trades["date"].nunique()
    assert loose.costs.sum() < tight.costs.sum()


def test_invalid_weights_are_refused():
    class Levered:
        name, lookback = "levered", 1

        def target_weights(self, history, current):
            return pd.Series(0.8, index=history.columns)

    with pytest.raises(ValueError, match="levered"):
        run(make_prices(n_days=20), Levered(), EngineConfig(first_decision=1))


def test_min_variance_prefers_the_quiet_asset():
    prices = make_prices(n_days=400, n_assets=4, vols=[0.005, 0.02, 0.02, 0.02], seed=7)
    res = run(prices, MinVariance(lookback=100, max_weight=0.6, turnover_penalty=0.0))
    final = res.weights.iloc[-1]
    assert final.idxmax() == "A0"
    assert final["A0"] == pytest.approx(0.6, abs=0.02)
    assert np.isclose(final.sum(), 1.0, atol=1e-6)


def test_exit_sells_at_last_price_and_hides_the_ticker():
    idx = pd.bdate_range("2020-01-01", periods=12)
    prices = pd.DataFrame({"a": [100.0] * 12, "b": [50.0] * 6 + [np.nan] * 6}, index=idx)
    spy = Spy()
    res = run(prices, spy, EngineConfig(cost_bps=0, first_decision=1))
    exit_row = res.trades[res.trades["reason"] == "exit"]
    assert list(exit_row["ticker"]) == ["b"] and exit_row["date"].iloc[0] == idx[6]
    assert exit_row["price"].iloc[0] == 50.0
    # Nothing was lost at the exit, and the cash went back into the survivor.
    assert res.equity.iloc[-1] == pytest.approx(100_000)
    assert res.weights["b"].iloc[-1] == 0 and res.weights["a"].iloc[-1] == pytest.approx(1.0)


def test_gap_inside_a_series_is_refused():
    idx = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.DataFrame({"a": [1.0, np.nan, 1.0, 1.0, 1.0]}, index=idx)
    with pytest.raises(ValueError, match="gaps"):
        run(prices, EqualWeight(), EngineConfig(first_decision=0))
