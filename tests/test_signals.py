import numpy as np
import pandas as pd
import pytest

from algo import __main__ as cli
from algo import signals
from core.prices import fetch

from .test_cli import random_walk_download


def _prices(n_days=1500, n=30, persistence=0.0, seed=0):
    """Each stock has a drift that changes once a quarter; with persistence > 0 the next quarter's drift follows the last one."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n_days)
    drift = np.zeros((n_days, n))
    d = rng.normal(0, 0.001, n)
    for start in range(0, n_days, 63):
        drift[start:start + 63] = d
        d = persistence * d + np.sqrt(1 - persistence**2) * rng.normal(0, 0.001, n)
    rets = drift + rng.normal(0, 0.01, (n_days, n))
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=[f"S{i}" for i in range(n)])


def test_month_ends_are_last_trading_days():
    idx = pd.bdate_range("2020-01-01", "2020-03-31")
    ends = signals.month_ends(idx)
    assert list(ends.strftime("%Y-%m-%d")) == ["2020-01-31", "2020-02-28", "2020-03-31"]


def test_scores_and_forward_returns_use_no_future_prices():
    idx = pd.bdate_range("2020-01-01", periods=300)
    prices = pd.DataFrame({"a": np.arange(1, 301, dtype=float)}, index=idx)
    score = signals.momentum_scores(prices, 252, 21)
    t = idx[-1]
    assert score.loc[t, "a"] == pytest.approx(prices["a"].iloc[-22] / prices["a"].iloc[-253] - 1)
    rows = signals.monthly_panel(prices, 63, 0)
    first = rows.index.get_level_values("date")[3]
    ends = signals.month_ends(idx)
    nxt = ends[ends.get_loc(first) + 1]
    assert rows.loc[(first, "a"), "fwd"] == pytest.approx(prices.loc[nxt, "a"] / prices.loc[first, "a"] - 1)


def test_exit_counts_with_its_last_price():
    idx = pd.bdate_range("2020-01-01", periods=200)
    prices = pd.DataFrame({"a": np.linspace(100, 120, 200), "b": np.linspace(100, 90, 200)}, index=idx)
    prices.loc[idx[150]:, "b"] = np.nan
    rows = signals.monthly_panel(prices, 21, 0)
    ends = signals.month_ends(idx)
    exit_month = ends[ends <= idx[149]][-1]
    assert (exit_month, "b") in rows.index
    assert rows.loc[(exit_month, "b"), "fwd"] == pytest.approx(prices["b"].iloc[149] / prices.loc[exit_month, "b"] - 1)
    assert not any(d > exit_month for d in rows.xs("b", level="ticker").index)


def test_persistent_drift_shows_positive_ic_and_noise_does_not():
    strong = signals.summarise(signals.monthly_stats(signals.monthly_panel(_prices(persistence=0.95), 126, 21)))
    noise = signals.summarise(signals.monthly_stats(signals.monthly_panel(_prices(persistence=0.0, seed=1), 126, 21)))
    assert strong["mean_ic"] > 0.05 and strong["ic_t"] > 2 and strong["spread_yr"] > 0
    assert abs(noise["ic_t"]) < 2.5 and abs(noise["mean_ic"]) < strong["mean_ic"]


def test_too_few_stocks_are_skipped_and_empty_summary():
    small = signals.monthly_stats(signals.monthly_panel(_prices(n=5), 126, 21))
    assert small.empty
    assert signals.summarise(small)["months"] == 0


def test_signal_command_end_to_end(tmp_path, monkeypatch, isolated_data):
    monkeypatch.setattr(fetch, "_download_history", random_walk_download)
    tickers = [f"T{i:02d}" for i in range(12)]
    config = tmp_path / "sig.yaml"
    config.write_text(f"start: '2016-01-01'\nend: '2020-12-31'\nuniverse: [{', '.join(tickers)}]\n"
                      "tuning: {first_test_year: 2019, grids: {}}\n", encoding="utf-8")
    report = cli.signal_config(config)
    for word in ("12-1 momentum", "6-1 momentum", "1-month return", "< 2019", ">= 2019", "By year"):
        assert word in report
    assert report.rstrip().endswith("not financial advice.")
