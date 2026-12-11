import numpy as np
import pandas as pd
import pytest

from algo import __main__ as cli
from algo.data import PanelError, load_panel, to_base_currency
from algo.engine import EngineConfig, run
from algo.optimize import estimation_returns
from algo.strategies import BuyAndHold, EqualWeight


def download_with_fx(ticker, start, end):
    """US stock flat at 100 USD; Swedish stock flat at 1000 SEK; USD/SEK climbs from 8 to 10."""
    idx = pd.bdate_range(start, end)
    if ticker == "USDSEK=X":
        hist = pd.DataFrame({"Close": np.linspace(8.0, 10.0, len(idx))}, index=idx)
        return hist, {}
    if ticker == "LATE":
        idx = idx[idx >= pd.Timestamp(start) + pd.DateOffset(months=3)]
    price = 1000.0 if ticker.endswith(".ST") else 100.0
    hist = pd.DataFrame({"Close": price, "Adj Close": price, "Volume": 1.0, "Dividends": 0.0}, index=idx)
    ccy = "SEK" if ticker.endswith(".ST") else "USD"
    return hist, {"longName": ticker, "exchange": "X", "currency": ccy, "quoteType": "EQUITY"}


def test_to_base_currency_uses_last_known_rate():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    prices = pd.Series([100.0, 100.0, 100.0], index=idx, name="X")
    fx = pd.Series([10.0, 11.0], index=pd.to_datetime(["2020-01-02", "2020-01-03"]))
    assert list(to_base_currency(prices, fx)) == [1000.0, 1100.0, 1100.0]


def test_panel_in_sek_carries_the_currency_move():
    panel = load_panel(["AAA", "BBB.ST"], "2021-01-04", "2021-06-30", download=download_with_fx, base_currency="SEK")
    assert panel.base_currency == "SEK"
    assert panel.currencies == {"AAA": "USD", "BBB.ST": "SEK"}
    us = panel.prices["AAA"]
    assert us.iloc[0] == pytest.approx(800.0) and us.iloc[-1] == pytest.approx(1000.0)
    assert (panel.prices["BBB.ST"] == 1000.0).all()


def test_mixed_currencies_without_base_are_refused():
    with pytest.raises(PanelError, match="base_currency"):
        load_panel(["AAA", "BBB.ST"], "2021-01-04", "2021-03-31", download=download_with_fx)


def test_only_sek_is_a_supported_base():
    with pytest.raises(PanelError, match="only SEK"):
        load_panel(["AAA"], "2021-01-04", "2021-03-31", download=download_with_fx, base_currency="EUR")


def test_a_ticker_that_starts_late_is_refused():
    with pytest.raises(PanelError, match="LATE"):
        load_panel(["AAA", "LATE"], "2021-01-04", "2021-12-31", download=download_with_fx)


def test_weekly_returns_compound_the_daily_ones():
    idx = pd.bdate_range("2021-01-04", periods=30)
    prices = pd.DataFrame({"a": 100 * 1.01 ** np.arange(30)}, index=idx)
    weekly = estimation_returns(prices, lookback=29, freq="weekly")
    assert weekly["a"].iloc[1] == pytest.approx(1.01 ** 5 - 1)
    with pytest.raises(ValueError):
        estimation_returns(prices, 10, "monthly")


def test_engine_charges_each_ticker_its_own_cost():
    prices = pd.DataFrame(100.0, index=pd.bdate_range("2021-01-04", periods=10), columns=["us", "se"])
    cfg = EngineConfig(cost_bps=10, cost_bps_by_ticker={"us": 35, "se": 10}, first_decision=0)
    res = run(prices, EqualWeight(rebalance_days=100), cfg)
    # Half the money in each: 50 000 * (0.0035 + 0.0010)
    assert res.costs.sum() == pytest.approx(225.0, rel=1e-6)
    only_us = run(prices[["us"]], BuyAndHold(ticker="us"), cfg)
    assert only_us.costs.sum() == pytest.approx(350.0, rel=1e-6)


def test_fx_fee_is_added_for_foreign_tickers_only():
    panel = load_panel(["AAA", "BBB.ST"], "2021-01-04", "2021-03-31", download=download_with_fx, base_currency="SEK")
    cfg = {"universe": ["AAA", "BBB.ST"], "engine": {"cost_bps": 10, "fx_fee_bps": 25}}
    engine_cfg, mean_cost = cli.engine_config(cfg, panel)
    assert engine_cfg.cost_bps_by_ticker == {"AAA": 35.0, "BBB.ST": 10.0}
    assert mean_cost == pytest.approx(0.00225)


def test_mixed_currency_config_end_to_end(tmp_path, monkeypatch):
    from core.prices import fetch

    def walk(ticker, start, end):
        hist, meta = download_with_fx(ticker, start, end)
        if ticker != "USDSEK=X":
            rng = np.random.default_rng(sum(map(ord, ticker)))
            hist["Close"] = hist["Close"] * np.cumprod(1 + rng.normal(0.0003, 0.012, len(hist)))
            hist["Adj Close"] = hist["Close"]
        return hist, meta

    monkeypatch.setattr(fetch, "_download_history", walk)
    config = tmp_path / "mix.yaml"
    config.write_text(
        "start: '2019-01-02'\nend: '2020-12-31'\nbase_currency: SEK\nuniverse: [AAA, BBB, CCC.ST, DDD.ST]\n"
        "strategies:\n  - {type: risk_parity, lookback: 120, return_freq: weekly}\n"
        "  - {type: min_variance, lookback: 120, return_freq: weekly, max_weight: 0.5}\n"
        "benchmarks:\n  - {type: buy_and_hold, ticker: SPY}\n"
        "engine: {cost_bps: 10, fx_fee_bps: 25}\n",
        encoding="utf-8",
    )
    report = cli.run_config(config, save=False)
    assert "currency SEK (converted from SEK, USD)" in report
    assert "+ 25 bps currency fee" in report
    assert "risk_parity" in report and "min_variance" in report


def download_with_gaps(ticker, start, end):
    if ticker == "GONE":
        return pd.DataFrame(columns=["Close", "Adj Close", "Volume", "Dividends"]), {}
    return download_with_fx(ticker, start, end)


def test_drop_unusable_leaves_out_late_and_missing_tickers():
    panel = load_panel(["AAA", "LATE", "GONE", "BBB.ST"], "2021-01-04", "2021-12-31",
                       download=download_with_gaps, base_currency="SEK", drop_unusable=True)
    assert list(panel.prices.columns) == ["AAA", "BBB.ST"]
    assert set(panel.dropped) == {"LATE", "GONE"}
    assert panel.dropped["LATE"].startswith("first price 2021-04")
    assert panel.dropped["GONE"].startswith("no data")
    with pytest.raises(PanelError):
        load_panel(["AAA", "GONE"], "2021-01-04", "2021-12-31", download=download_with_gaps, base_currency="SEK")


def test_run_with_drop_unusable_reports_what_was_left_out(tmp_path, monkeypatch, isolated_data):
    from core.prices import fetch
    monkeypatch.setattr(fetch, "_download_history", download_with_gaps)
    config = tmp_path / "mine.yaml"
    config.write_text(
        "start: '2021-01-04'\nend: '2022-06-30'\nbase_currency: SEK\ndrop_unusable: true\n"
        "universe: [AAA, LATE, GONE, BBB.ST, CCC.ST]\n"
        "strategies:\n  - {type: risk_parity, lookback: 60}\nbenchmarks:\n  - {type: equal_weight}\n",
        encoding="utf-8",
    )
    report = cli.run_config(config, save=False)
    assert "Left out (2" in report and "LATE first price" in report and "GONE no data" in report
    assert "3 tickers" in report
