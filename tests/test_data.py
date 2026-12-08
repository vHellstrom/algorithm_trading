import pandas as pd
import pytest

from algo.data import PanelError, align, load_panel, total_return_index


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
    prices, filled = align({"a": a, "b": b})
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
