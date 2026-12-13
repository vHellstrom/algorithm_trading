import numpy as np
import pandas as pd
import pytest
import yaml

from algo import __main__ as cli
from algo import valuation as v
from algo.engine import EngineConfig, run
from algo.strategies import ValuationBand
from core.paths import REPO_ROOT
from core.prices import fetch


def quarters(ticker, eps_by_quarter, first_end="2018-03-31", lag_days=25):
    """Quarterly rows: period ends every quarter, reported `lag_days` later."""
    ends = pd.date_range(first_end, periods=len(eps_by_quarter), freq="QE")
    return pd.DataFrame({"ticker": ticker, "period_end": ends, "report_date": ends + pd.Timedelta(days=lag_days),
                         "eps": eps_by_quarter, "months": 3})


def clean(df):
    return v.clean_fundamentals(df)


# --- TTM EPS, point in time ------------------------------------------------------

def test_ttm_switches_on_report_date_not_period_end():
    rows = clean(quarters("X", [1.0, 1.0, 1.0, 1.0, 2.0]))
    events = v.per_share_events(rows)
    assert np.isnan(events["eps"].iloc[2])            # only three quarters known
    assert events["eps"].iloc[3] == 4.0
    days = pd.bdate_range("2019-03-20", "2019-05-10")
    daily = v.per_share_daily(events, days)
    q5_end, q5_report = pd.Timestamp("2019-03-31"), pd.Timestamp("2019-04-25")
    assert daily.loc[days[days > q5_end][0], "eps"] == 4.0     # quarter over, not yet reported
    assert daily.loc[days[days < q5_report][-1], "eps"] == 4.0
    assert daily.loc[q5_report, "eps"] == 5.0                    # usable from the report day's close


def test_restatement_counts_only_from_its_own_report_date():
    rows = quarters("X", [1.0, 1.0, 1.0, 1.0])
    restated = rows.iloc[[0]].assign(eps=0.5, report_date=pd.Timestamp("2019-06-01"))
    events = v.per_share_events(clean(pd.concat([rows, restated])))
    assert events.loc[pd.Timestamp("2019-01-25"), "eps"] == 4.0
    assert events.loc[pd.Timestamp("2019-06-01"), "eps"] == 3.5


def test_annual_history_then_quarters():
    annual = pd.DataFrame({"ticker": "X", "period_end": pd.to_datetime(["2016-12-31", "2017-12-31"]),
                           "report_date": pd.to_datetime(["2017-02-10", "2018-02-10"]), "eps": [3.0, 3.6], "months": 12})
    rows = clean(pd.concat([annual, quarters("X", [1.0, 1.0, 1.0, 1.1, 1.2])]))
    events = v.per_share_events(rows)
    assert events.loc[pd.Timestamp("2018-02-10"), "eps"] == 3.6
    assert events.loc[pd.Timestamp("2018-02-10"), "eps_prev"] == 3.0
    assert events.loc[pd.Timestamp("2018-10-25"), "eps"] == 3.6          # three quarters: the last full year stands
    assert events.loc[pd.Timestamp("2019-01-25"), "eps"] == pytest.approx(4.1)
    assert events.loc[pd.Timestamp("2019-01-25"), "eps_prev"] == 3.6      # the 2017 full year
    assert events.loc[pd.Timestamp("2019-04-25"), "eps"] == pytest.approx(4.3)


def test_bad_rows_are_refused(tmp_path):
    path = tmp_path / "eps.csv"
    path.write_text("ticker,period_end,report_date,eps,months\nX,2020-03-31,2020-03-01,1.0,3\n")
    with pytest.raises(ValueError, match="report_date before period_end"):
        v.read_fundamentals(path)
    path.write_text("ticker,period_end,report_date,eps,months\nX,2020-03-31,2020-04-20,1.0,6\n")
    with pytest.raises(ValueError, match="months must be 3 or 12"):
        v.read_fundamentals(path)
    path.write_text("ticker,period_end,eps\nX,2020-03-31,1.0\n")
    with pytest.raises(ValueError, match="report_date"):
        v.read_fundamentals(path)


# --- bands ------------------------------------------------------------------

def cycling_pe(n_days=2000, low=6.0, high=12.0, period_days=500, eps=1.0, start="2012-01-02"):
    idx = pd.bdate_range(start, periods=n_days)
    pe = low + (high - low) * (0.5 + 0.5 * np.sin(2 * np.pi * np.arange(n_days) / period_days))
    return pd.Series(pe * eps, index=idx), pd.Series(eps, index=idx)


def test_band_percentiles_and_implied_prices():
    settings = v.BandSettings(window_years=4, min_years=2)
    close, eps = cycling_pe()
    table = v.bands(close, eps, settings)
    assert table["pct"].iloc[: settings.min_days - 1].isna().all()
    late = table.iloc[1500:]
    assert late["pct"].loc[late["multiple"].idxmin()] < 0.05
    assert late["pct"].loc[late["multiple"].idxmax()] > 0.95
    assert ((late["q_low"] > 6) & (late["q_low"] < 7.5)).all()
    assert ((late["q_high"] > 10.5) & (late["q_high"] < 12)).all()
    assert np.allclose(late["buy_price"], late["q_low"] * 1.0)


def test_band_uses_only_the_past():
    settings = v.BandSettings(window_years=4, min_years=2)
    close, eps = cycling_pe()
    full = v.bands(close, eps, settings)
    cut = v.bands(close.iloc[:1200], eps.iloc[:1200], settings)
    pd.testing.assert_frame_equal(full.iloc[:1200], cut)


def test_loss_makes_no_multiple():
    settings = v.BandSettings(window_years=1, min_years=0.5)
    close, eps = cycling_pe(n_days=400)
    eps.iloc[300:] = -1.0
    table = v.bands(close, eps, settings)
    assert table["multiple"].iloc[300:].isna().all() and table["pct"].iloc[300:].isna().all()


def test_settings_are_checked():
    with pytest.raises(ValueError):
        v.BandSettings.from_config({"buy_below": 0.8, "sell_above": 0.2})
    with pytest.raises(ValueError):
        v.BandSettings.from_config({"window_years": 2, "min_years": 3})


def test_hold_states_hysteresis():
    pct = pd.DataFrame({"A": [np.nan, 0.5, 0.1, 0.5, np.nan, 0.85, 0.5, 0.15]},
                       index=pd.bdate_range("2020-01-01", periods=8))
    states = v.hold_states(pct, 0.2, 0.8)
    assert states["A"].tolist() == [False, False, True, True, True, False, False, True]
    stats = v.trade_stats(states)
    assert stats["entries"] == 2 and stats["round_trips"] == 1


def test_trap_flag_when_cheap_and_eps_falling():
    settings = v.BandSettings()
    row = pd.Series({"pct": 0.1, "eps": 6.0, "eps_prev": 7.0, "period_end": pd.Timestamp("2026-09-30"),
                     "per_share": 6.0})
    assert "possible trap" in "; ".join(v.flags(row, settings, pd.Timestamp("2026-12-01"), 2000))
    row["eps"] = 7.5
    assert v.flags(row, settings, pd.Timestamp("2026-12-01"), 2000) == []
    assert "report missing" in "; ".join(v.flags(row, settings, pd.Timestamp("2027-04-01"), 2000))


# --- strategy through the engine -----------------------------------------------

def test_valuation_band_strategy_sleeves_and_cash():
    idx = pd.bdate_range("2020-01-01", periods=60)
    prices = pd.DataFrame({"A": np.linspace(100, 130, 60), "B": np.linspace(100, 90, 60)}, index=idx)
    states = pd.DataFrame(False, index=idx, columns=["A", "B"])
    states.loc[idx[10]:, "A"] = True
    states.loc[idx[40]:, "A"] = False
    states.loc[idx[20]:, "B"] = True
    result = run(prices, ValuationBand(states), EngineConfig(cost_bps=0, band=0.02, first_decision=1))
    w = result.weights
    assert w.iloc[10].sum() == 0                                  # decided on day 10, filled on day 11
    assert w.iloc[11]["A"] == pytest.approx(0.5) and w.iloc[11]["B"] == 0
    assert w.iloc[21]["B"] == pytest.approx(0.5, abs=0.02)
    assert w.iloc[30]["A"] > 0.5 > w.iloc[30]["B"]                # no daily reset: the winner drifts up
    assert w.iloc[41]["A"] == 0 and w.iloc[41]["B"] == pytest.approx(0.5)
    assert set(result.trades["date"]) == {idx[11], idx[21], idx[41]}


def test_core_holding_keeps_part_of_the_sleeve():
    idx = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.DataFrame({"A": 100.0, "B": 100.0}, index=idx)
    states = pd.DataFrame(False, index=idx, columns=["A", "B"])
    result = run(prices, ValuationBand(states, core=0.25), EngineConfig(cost_bps=0, first_decision=1))
    assert result.weights.iloc[-1].tolist() == pytest.approx([0.125, 0.125])


# --- command line ------------------------------------------------------------------

def cycling_download(ticker, start, end):
    idx = pd.bdate_range(start, end)
    t = np.arange(len(idx))
    phase = {"AAA": 0.0, "BBB": 2.0, "CCC": 4.0}[ticker]
    growth = 1.0005 ** t
    close = growth * (9 + 3 * np.sin(2 * np.pi * t / 520 + phase))
    hist = pd.DataFrame({"Close": close, "Adj Close": close, "Volume": 1.0, "Dividends": 0.0}, index=idx)
    return hist, {"longName": ticker, "exchange": "STO", "currency": "SEK", "quoteType": "EQUITY"}


def eps_rows(ticker, start="2014-03-31", end="2024-09-30", falling_from=None):
    ends = pd.date_range(start, end, freq="QE")
    t = np.array([(e - pd.Timestamp("2014-01-01")).days * 252 / 365 for e in ends])
    eps = 1.0005 ** t / 4
    if falling_from is not None:
        eps = np.where(ends >= pd.Timestamp(falling_from), eps * 0.6, eps)
    return pd.DataFrame({"ticker": ticker, "period_end": ends.date, "report_date": (ends + pd.Timedelta(days=21)).date,
                         "eps": eps.round(4), "months": 3})


def test_valuation_command_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_download_history", cycling_download)
    pd.concat([eps_rows("AAA"), eps_rows("BBB", falling_from="2023-12-31"), eps_rows("CCC"),
               eps_rows("ZZZ")]).to_csv(tmp_path / "eps.csv", index=False)
    config = tmp_path / "watch.yaml"
    config.write_text(yaml.safe_dump({
        "start": "2014-01-01", "end": "2024-12-31", "fundamentals": "eps.csv",
        "bands": {"window_years": 4, "min_years": 2},
        "stocks": ["AAA", "BBB", {"ticker": "CCC", "multiple": "pe"}],
        "backtest": {"core": 0.0},
    }), encoding="utf-8")
    report = cli.valuation_config(config, backtest=True)
    print(report)
    assert "AAA" in report and "buy below" in report
    assert "In the EPS file but not on the watchlist: ZZZ" in report
    assert "valuation_band" in report and "hold_all" in report
    assert "Sharpe gap vs" in report
    assert "Next 12-month total return by zone" in report
    assert report.rstrip().endswith("not financial advice.")
    # BBB earns 40 % less from 2024 (vs 13 % growth): TTM EPS is down 32 % on a year earlier.
    status = report.split("\n\n")[1]
    bbb = next(line for line in status.splitlines() if line.startswith("BBB"))
    assert "-32%" in bbb


def test_example_watchlist_parses():
    folder = REPO_ROOT / "configs" / "valuation"
    cfg = yaml.safe_load((folder / "watchlist_example.yaml").read_text(encoding="utf-8"))
    v.BandSettings.from_config(cfg["bands"])
    rows = v.read_fundamentals(folder / cfg["fundamentals"])
    assert set(rows["ticker"]) == {"EXAMPLE.ST"}
    assert cli._watchlist(cfg) == [("NORION.ST", "pe")]


def test_price_to_book_uses_latest_book_value():
    rows = quarters("X", [1.0] * 8).assign(bvps=[10, 10, 10, 10, 20, 20, 20, 20])
    close = pd.Series(30.0, index=pd.bdate_range("2018-01-01", "2020-06-30"))
    s = v.stock_bands("X", close, clean(rows), "pb", v.BandSettings(window_years=1, min_years=0.5))
    assert s.table.loc["2018-12-31", "multiple"] == 3.0
    assert s.table.loc["2019-12-31", "multiple"] == 1.5
    with pytest.raises(ValueError, match="multiple"):
        v.stock_bands("X", close, clean(rows), "ev_ebit", v.BandSettings())
