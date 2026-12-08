"""
Load a panel of daily total-return prices from finance_hub's shared price store.

A strategy sees one wide frame: one column per ticker, one row per trading day,
values are a total-return index in the instrument's own currency (USD for the US
universe). Dividends are reinvested on the ex-date at that day's close, the same
convention as finance_hub's back-test. We rebuild the index from `close` plus
the dividend column instead of using Yahoo's `adj_close`, so `adj_close` stays an
independent answer key and dividends can never be counted twice.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from core.prices import fetch

MAX_FFILL_DAYS = 5


class PanelError(RuntimeError):
    """The data can't support a backtest (missing ticker, long gap). Never silently patched."""


@dataclass
class Panel:
    prices: pd.DataFrame          # total-return index, one column per ticker
    filled: pd.DataFrame          # True where a value was forward-filled
    currencies: dict[str, str]

    @property
    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change().iloc[1:]


def total_return_index(close: pd.Series, dividends: pd.Series) -> pd.Series:
    """
    Growth of one unit bought at the first close, with dividends reinvested at the
    ex-date close: TR_t = TR_{t-1} * (close_t + div_t) / close_{t-1}.
    """
    close = close.sort_index().astype("float64")
    divs = dividends.reindex(close.index).fillna(0.0) if len(dividends) else 0.0
    growth = (close + divs) / close.shift(1)
    tr = growth.fillna(1.0).cumprod() * close.iloc[0]
    return tr.rename(close.name)


def align(series: dict[str, pd.Series], max_ffill: int = MAX_FFILL_DAYS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Put every ticker on one calendar (the union of their trading days), starting on
    the first day all of them have a price. Forward-fill short gaps (a closed
    exchange: yesterday's price stands); refuse gaps longer than `max_ffill`.
    """
    frame = pd.DataFrame(series).sort_index()
    first_common = max(s.first_valid_index() for s in series.values())
    frame = frame.loc[first_common:]
    missing = frame.isna()
    for ticker in frame.columns:
        runs = missing[ticker].astype(int).groupby((~missing[ticker]).cumsum()).sum()
        if runs.max() > max_ffill:
            raise PanelError(f"{ticker} has a gap of {int(runs.max())} trading days; refusing to fill it.")
    return frame.ffill(), missing


def load_panel(
    tickers: list[str],
    start,
    end,
    db_path: Path | str | None = None,
    download=None,
) -> Panel:
    """
    Fetch (or read from the store) every ticker and build the panel.
    `download` replaces the Yahoo call in tests (see core.prices.fetch.get_instrument).
    """
    series, currencies = {}, {}
    for ticker in tickers:
        try:
            inst = fetch.get_instrument(ticker, start, end, db_path=db_path, download=download)
        except fetch.DataError as exc:
            raise PanelError(str(exc)) from exc
        series[ticker] = total_return_index(inst.prices, inst.dividends)
        currencies[ticker] = inst.currency
    if len(set(currencies.values())) > 1:
        raise PanelError(f"Mixed currencies {currencies}; this version trades one currency only.")
    prices, filled = align(series)
    return Panel(prices=prices, filled=filled, currencies=currencies)
