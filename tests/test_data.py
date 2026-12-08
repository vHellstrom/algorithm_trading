import pandas as pd
import pytest

from algo.data import PanelError, align, large_moves, load_panel, total_return_index


def test_total_return_reinvests_dividend_on_ex_date():
    idx = pd.bdate_range("2020-01-01", periods=3)
    close = pd.Series([100.0, 98.0, 98.0], index=idx, name="X")
    divs = pd.Series([2.0], index=[idx[1]])
    tr = total_return_index(close, divs)
    # The price fell by exactly the dividend: total return is flat.
    assert list(tr) == pytest.approx([100.0, 100.0, 100.0])


def test_align_forward_fills_short_gaps_and_starts_when_all_have_data():
    idx = pd.bdate_range("2020-01-01", periods=6)
    a = pd.Series([1, 2, 3, 4, 5, 6.0], index=idx)
    b = pd.Series([10, 11, None, 13, 14], index=idx[1:]).dropna()
    prices, filled, exits = align({"a": a, "b": b})
    assert exits == {}
    assert prices.index[0] == idx[1]
    assert prices.loc[idx[3], "b"] == 11
    assert filled.loc[idx[3], "b"]


def test_align_refuses_long_gaps():
    idx = pd.bdate_range("2020-01-01", periods=20)
    a = pd.Series(range(20), index=idx, dtype=float)
    b = pd.concat([a.iloc[:3], a.iloc[12:]])
    with pytest.raises(PanelError, match="gap of 9"):
        align({"a": a, "b": b})


def fake_download(ticker, start, end):
    idx = pd.bdate_range(start, end)
    hist = pd.DataFrame({"Close": 100.0, "Adj Close": 100.0, "Volume": 1.0, "Dividends": 0.0}, index=idx)
    hist.loc[idx[5], "Dividends"] = 1.0
    meta = {"longName": f"{ticker} Inc", "exchange": "NMS", "currency": "USD", "quoteType": "EQUITY"}
    return hist, meta


def test_load_panel_through_the_vendored_store(isolated_data):
    panel = load_panel(["AAA", "BBB"], "2021-01-01", "2021-03-01", download=fake_download)
    assert list(panel.prices.columns) == ["AAA", "BBB"]
    assert panel.currencies == {"AAA": "USD", "BBB": "USD"}
    assert panel.prices["AAA"].iloc[-1] == pytest.approx(101.0)
    assert (isolated_data / "investor" / "prices.db").exists()


def test_a_series_that_stops_is_an_exit_not_a_gap():
    idx = pd.bdate_range("2020-01-01", periods=30)
    a = pd.Series(range(1, 31), index=idx, dtype=float)
    b = a.iloc[:12] * 2
    prices, filled, exits = align({"a": a, "b": b})
    assert exits == {"b": idx[11]}
    assert prices["b"].iloc[12:].isna().all()
    assert not filled["b"].iloc[12:].any()


def test_a_series_that_stops_just_before_the_end_is_filled():
    idx = pd.bdate_range("2020-01-01", periods=30)
    a = pd.Series(range(1, 31), index=idx, dtype=float)
    prices, filled, exits = align({"a": a, "b": a.iloc[:27]})
    assert exits == {}
    assert prices["b"].iloc[-1] == 27


def test_large_moves_lists_jumps():
    idx = pd.bdate_range("2020-01-01", periods=4)
    prices = pd.DataFrame({"a": [100, 101, 70, 71.0], "b": [10, 10, 10, 10.0]}, index=idx)
    hits = large_moves(prices, threshold=0.25)
    assert list(hits["ticker"]) == ["a"] and hits["date"].iloc[0] == idx[2]
