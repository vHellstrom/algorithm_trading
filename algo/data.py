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

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from core.prices import fetch

MAX_FFILL_DAYS = 5


class PanelError(RuntimeError):
    """The data can't support a backtest (missing ticker, long gap). Never silently patched."""


@dataclass
class Panel:
    prices: pd.DataFrame          # total-return index, one column per ticker; NaN after an exit
    filled: pd.DataFrame          # True where a value was forward-filled
    currencies: dict[str, str]
    exits: dict[str, pd.Timestamp] = field(default_factory=dict)  # last trading day of tickers that stopped
    base_currency: str = ""       # the currency `prices` is in
    dropped: dict[str, str] = field(default_factory=dict)  # ticker -> why it was left out (drop_unusable only)

    @property
    def returns(self) -> pd.DataFrame:
        return self.prices.pct_change(fill_method=None).iloc[1:]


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


def align(
    series: dict[str, pd.Series], max_ffill: int = MAX_FFILL_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Timestamp]]:
    """
    Put every ticker on one calendar (the union of their trading days), starting on
    the first day all of them have a price. Forward-fill short gaps (a closed
    exchange: yesterday's price stands); refuse longer gaps inside a series.

    A series that stops more than `max_ffill` days before the panel ends is an exit
    (delisted, acquired): its prices stay NaN after its last day, and the exit date
    is returned so the engine can sell it. A universe fixed at the start date must
    keep its leavers, or the backtest only ever holds survivors.
    """
    frame = pd.DataFrame(series).sort_index()
    first_common = max(s.first_valid_index() for s in series.values())
    frame = frame.loc[first_common:]
    exits: dict[str, pd.Timestamp] = {}
    for ticker in frame.columns:
        last = frame[ticker].last_valid_index()
        tail = len(frame.loc[last:]) - 1
        if tail > max_ffill:
            exits[ticker] = last
        inner = frame[ticker].loc[:last].isna()
        runs = inner.astype(int).groupby((~inner).cumsum()).sum()
        if len(runs) and runs.max() > max_ffill:
            raise PanelError(f"{ticker} has a gap of {int(runs.max())} trading days; refusing to fill it.")
    filled = frame.isna()
    prices = frame.ffill()
    for ticker, last in exits.items():
        prices.loc[prices.index > last, ticker] = float("nan")
        filled.loc[filled.index > last, ticker] = False
    return prices, filled, exits


def large_moves(prices: pd.DataFrame, threshold: float = 0.25) -> pd.DataFrame:
    """
    Days on which a total-return series moved more than `threshold` in one day.
    Real crashes happen, but so do data errors: a spin-off Yahoo didn't adjust for
    shows up as a one-day loss the holder never had. Printed with every run so a
    suspicious jump gets looked at.
    """
    rets = prices.pct_change(fill_method=None)
    hits = rets.stack()
    hits = hits[hits.abs() > threshold]
    return hits.rename("move").reset_index().rename(columns={"level_0": "date", "level_1": "ticker"})


LATE_START_DAYS = 10


def to_base_currency(series: pd.Series, fx: pd.Series) -> pd.Series:
    """
    Multiply a local-currency price series by the rate into the base currency on the
    same day. FX trades on days an exchange is closed and vice versa; the last known
    rate stands for a day without one (never interpolated).
    """
    rate = fx.sort_index().reindex(series.index.union(fx.index)).ffill().reindex(series.index)
    if rate.isna().any():
        first = rate[rate.isna()].index[0]
        raise PanelError(f"No exchange rate for {series.name} on or before {first.date()}.")
    return series * rate


def load_panel(
    tickers: list[str],
    start,
    end,
    db_path: Path | str | None = None,
    download=None,
    base_currency: str | None = None,
    drop_unusable: bool = False,
) -> Panel:
    """
    Fetch (or read from the store) every ticker and build the panel.

    With `base_currency` (only "SEK": finance_hub's store keeps rates into SEK),
    every series is converted, so returns include the currency move, as they do for
    a Swedish investor holding the stock. Without it, all tickers must share one
    currency.

    With `drop_unusable`, a ticker Yahoo has no data for, or one that starts more
    than LATE_START_DAYS after `start`, is left out and listed in `Panel.dropped`
    instead of stopping the run. Meant for a universe picked today (e.g. current
    holdings), where recent listings are expected; a universe fixed at the start
    date should keep the default and fail loudly.

    `download` replaces the Yahoo call in tests (see core.prices.fetch.get_instrument).
    """
    if base_currency is not None and base_currency.upper() != "SEK":
        raise PanelError(f"base_currency {base_currency!r}: only SEK is supported (the price store keeps rates into SEK).")
    series, currencies, dropped = {}, {}, {}
    for ticker in tickers:
        try:
            inst = fetch.get_instrument(ticker, start, end, db_path=db_path, download=download)
        except fetch.DataError as exc:
            if not drop_unusable:
                raise PanelError(str(exc)) from exc
            dropped[ticker] = f"no data ({exc})"
            continue
        series[ticker] = total_return_index(inst.prices, inst.dividends)
        currencies[ticker] = inst.currency
    late = {t: s.index[0].date() for t, s in series.items()
            if s.index[0] > pd.Timestamp(start) + pd.DateOffset(days=LATE_START_DAYS)}
    if late and drop_unusable:
        for t, first in late.items():
            dropped[t] = f"first price {first}"
            del series[t], currencies[t]
        late = {}
    if not series:
        raise PanelError(f"No usable tickers left: {dropped}")
    if late:
        raise PanelError(
            f"These tickers have no prices until well after the start ({pd.Timestamp(start).date()}): {late}. "
            "The panel would silently start late. Check the ticker (Yahoo may keep old history under a "
            "previous symbol) or move the start date."
        )
    if base_currency is None:
        if len(set(currencies.values())) > 1:
            raise PanelError(f"Mixed currencies {currencies}; set base_currency: SEK in the config.")
    else:
        for ccy in sorted(set(currencies.values())):
            try:
                fx = fetch.get_fx_to_sek(ccy, start, end, db_path=db_path, download=download)
            except fetch.DataError as exc:
                raise PanelError(str(exc)) from exc
            for ticker in [t for t, c in currencies.items() if c == ccy]:
                series[ticker] = to_base_currency(series[ticker], fx)
    prices, filled, exits = align(series)
    return Panel(prices=prices, filled=filled, currencies=currencies, exits=exits,
                 base_currency=(base_currency or next(iter(currencies.values()))).upper(), dropped=dropped)
