"""
All contact with the outside world happens here.

Two things come from Yahoo: an instrument's price/dividend history, and the
exchange rates needed to express it in SEK. Everything is written to the shared
price store (`core.prices.store`) on the way through, so the second time you ask
for the same range no request is made at all.

There are two download paths into the same store:

* per ticker (`get_instrument`, `get_fx_to_sek`): one `Ticker.history` call with
  retries, used on demand by the back-test page. Returns plain pandas objects.
* batched (`fetch_many`): one `yf.download` call per chunk of tickers, used by
  the command line (`python -m core.prices fetch`) to keep the whole ticker set
  up to date.

Nothing in this module knows anything about portfolios or returns, or about
which tickers the investor tools want: that lives in `investor/`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterable
from zoneinfo import ZoneInfo

import pandas as pd

from . import store

# Yahoo tolerates a handful of requests in a row and then starts refusing.
# One second between calls keeps a 20-instrument portfolio comfortably inside
# what it allows, and the cache means we rarely make more than a few anyway.
POLITE_DELAY_SECONDS = 1.0
MAX_ATTEMPTS = 3


class DataError(RuntimeError):
    """Raised when data cannot be obtained. Never returns an empty series instead."""


@dataclass
class Instrument:
    """Everything we know about one ticker after fetching it."""

    ticker: str
    name: str
    exchange: str
    currency: str            # already normalised: 'GBp' becomes 'GBP'
    quote_type: str = ""
    prices: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    adj_close: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    dividends: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    price_divisor: float = 1.0   # 100 for pence-quoted London listings

    @property
    def first_date(self):
        return self.prices.index[0] if len(self.prices) else None

    @property
    def last_date(self):
        return self.prices.index[-1] if len(self.prices) else None

    @property
    def n_days(self) -> int:
        return len(self.prices)


def _import_yfinance():
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - environment problem, not logic
        raise DataError(
            "yfinance is not installed. Run:  pip install -r requirements.txt"
        ) from exc
    return yf


def _download_history(ticker: str, start, end) -> tuple[pd.DataFrame, dict]:
    """
    One yfinance call, with retries.

    auto_adjust=False is deliberate and important: it keeps 'Close' as the price
    actually traded (split-adjusted only) and gives us a separate 'Dividends'
    column. The engine simulates dividend reinvestment explicitly from those two,
    and keeps 'Adj Close' aside purely as an independent check (test 4).
    """
    yf = _import_yfinance()
    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            tk = yf.Ticker(ticker)
            hist = tk.history(
                start=pd.Timestamp(start),
                end=pd.Timestamp(end) + pd.Timedelta(1, "D"),  # yfinance end is exclusive
                auto_adjust=False,
                actions=True,
            )
            meta = dict(getattr(tk, "history_metadata", {}) or {})
            if hist is not None and not hist.empty:
                return hist, meta
            last_error = "Yahoo returned an empty table"
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        if attempt < MAX_ATTEMPTS:
            time.sleep(POLITE_DELAY_SECONDS * attempt * 2)

    raise DataError(
        f"'{ticker}' returned no usable data ({last_error}).\n"
        f"  Most likely the ticker is misspelled. Yahoo suffixes: "
        f".ST Stockholm, .OL Oslo, .CO Copenhagen, .HE Helsinki, "
        f".L London, .AS Amsterdam, .DE Xetra, none for US.\n"
        f"  Swedish share classes use a hyphen: VOLV-B.ST, not VOLVB.ST."
    )


def _normalise_currency(raw: str | None) -> tuple[str, float]:
    """
    Return (currency_code, divisor).

    London sometimes quotes in pence rather than pounds, which Yahoo reports as
    the lowercase 'GBp'. A price of 4 500 there means GBP 45.00. Treating that
    as 4 500 pounds would overstate the holding a hundredfold, so we divide the
    price by 100 and convert using the ordinary GBP rate. Same idea for South
    African cents (ZAc) and Israeli agorot (ILA), included for completeness.
    """
    if not raw:
        raise DataError("Yahoo did not report a currency for this instrument.")
    minor = {"GBp": ("GBP", 100.0), "ZAc": ("ZAR", 100.0), "ILA": ("ILS", 100.0)}
    if raw in minor:
        return minor[raw]
    return raw.upper(), 1.0


def _instrument_meta(ticker: str, raw_meta: dict) -> dict:
    currency, divisor = _normalise_currency(raw_meta.get("currency"))
    return {
        "ticker": ticker,
        "name": raw_meta.get("longName") or raw_meta.get("shortName") or ticker,
        "exchange": raw_meta.get("fullExchangeName") or raw_meta.get("exchangeName") or "?",
        "currency": currency,
        "quote_type": raw_meta.get("instrumentType", ""),
        "price_divisor": divisor,
    }


def _save_history(conn, ticker: str, hist: pd.DataFrame) -> None:
    """Store Close, Adj Close, Volume and Dividends from one yfinance history table."""
    if hist is None or hist.empty:
        return

    renamed = {"Close": "close", "Adj Close": "adj_close", "Volume": "volume"}
    bars = hist[[c for c in renamed if c in hist.columns]].rename(columns=renamed)
    store.upsert_prices(conn, ticker, bars)

    if "Dividends" in hist.columns:
        store.upsert_dividends(conn, ticker, hist["Dividends"])


def get_instrument(
    ticker: str,
    start,
    end,
    db_path: Path | str | None = None,
    force: bool = False,
    download: Callable[[str, object, object], tuple[pd.DataFrame, dict]] | None = None,
) -> Instrument:
    """
    Fetch one instrument over [start, end], using the store where possible.

    Raises DataError - never returns an empty Instrument. A silently empty
    series is the single most dangerous failure mode in this app: it looks like
    "this holding contributed nothing" and produces a plausible, wrong chart.

    `download(ticker, start, end) -> (history, metadata)` replaces the Yahoo
    call (tests, and the back-test module's own patchable hook).
    """
    ticker = ticker.strip()
    if not ticker:
        raise DataError("Empty ticker.")
    download = download or _download_history

    with store.connect(db_path) as conn:
        need = (store.to_iso(start), store.to_iso(end)) if force else store.missing_range(
            conn, ticker, start, end
        )
        meta_row = store.read_instrument(conn, ticker)

        # A ticker that only has batched rows (fetch_many) has no instruments
        # row for most exchanges, and the back-test needs the currency: so a
        # missing row triggers a download even when the range is covered.
        if need is not None or meta_row is None:
            fetch_start, fetch_end = need or (store.to_iso(start), store.to_iso(end))
            hist, raw_meta = download(ticker, fetch_start, fetch_end)

            meta_row = _instrument_meta(ticker, raw_meta)
            divisor = meta_row["price_divisor"]
            # Convert pence to pounds (etc.) ONCE, here, before anything is
            # stored. Everything downstream - cache, engine, charts - then deals
            # only in major units, and no later step has to remember this rule.
            if divisor != 1.0:
                for col in ("Close", "Open", "High", "Low", "Adj Close", "Dividends"):
                    if col in hist.columns:
                        hist[col] = hist[col] / divisor

            store.upsert_instrument(conn, ticker, meta_row)
            _save_history(conn, ticker, hist)
            store.note_fetch(conn, ticker, fetch_start, fetch_end)

        bars = store.bars_on(conn, ticker, start, end)
        prices = bars["close"].dropna().rename(ticker)
        adj = bars["adj_close"].dropna().rename(ticker)
        divs = store.read_dividends(conn, ticker, start, end)

    if prices.empty:
        raise DataError(
            f"'{ticker}' has no price data between {store.to_iso(start)} and {store.to_iso(end)}. "
            f"The instrument may not have existed yet over this period."
        )

    return Instrument(
        ticker=ticker,
        name=meta_row["name"] or ticker,
        exchange=meta_row["exchange"] or "?",
        currency=meta_row["currency"],
        quote_type=meta_row["quote_type"] or "",
        prices=prices,
        adj_close=adj,
        dividends=divs,
        price_divisor=float(meta_row.get("price_divisor", 1.0)),
    )


# --------------------------------------------------------------------------
# Exchange rates
# --------------------------------------------------------------------------

def fx_pair_symbol(currency: str) -> str:
    """'USD' -> 'USDSEK=X'. Yahoo's own notation, so we get the same calendar."""
    return f"{currency.upper()}SEK=X"


def get_fx_to_sek(
    currency: str,
    start,
    end,
    db_path: Path | str | None = None,
    force: bool = False,
    download: Callable[[str, object, object], tuple[pd.DataFrame, dict]] | None = None,
) -> pd.Series:
    """
    Daily rate that turns one unit of `currency` into SEK.

    SEK itself is a constant 1.0 - no request, no chance of a missing day.
    """
    currency = currency.upper()
    if currency == "SEK":
        idx = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D")
        return pd.Series(1.0, index=idx, name="SEK")

    pair = fx_pair_symbol(currency)
    download = download or _download_history

    with store.connect(db_path) as conn:
        need = (store.to_iso(start), store.to_iso(end)) if force else store.missing_range(
            conn, pair, start, end
        )
        if need is not None:
            hist, _ = download(pair, need[0], need[1])
            store.upsert_fx(conn, pair, hist["Close"])
            store.note_fetch(conn, pair, need[0], need[1])
        rates = store.fx_on(conn, pair, start, end)

    if rates.empty:
        raise DataError(f"No exchange rate data for {pair} over the requested period.")
    return rates.rename(currency)


# The two sources are not measuring quite the same thing, so they never agree
# exactly. The ECB publishes ONE reference rate per day, fixed at 14:15 CET.
# Yahoo's USDSEK=X is a spot quote from whenever its day happens to close. On a
# day the krona moves, half a percent between the two is ordinary, not an error.
#
# A single day above this threshold therefore means very little. A persistent
# gap means the FX series is wrong - and every SEK figure in the app rests on
# it. That is why the window check below exists and reports the MEDIAN: one
# noisy day cannot trip it, but a systematic bias cannot hide in it either.
FX_TOLERANCE = 0.01


def _frankfurter_rate(currency: str, day: str) -> float:
    import requests

    resp = requests.get(
        f"https://api.frankfurter.dev/v1/{day}",
        params={"base": currency, "symbols": "SEK"},
        timeout=15,
    )
    resp.raise_for_status()
    return float(resp.json()["rates"]["SEK"])


def ecb_cross_check(
    currency: str, on_date, yahoo_rate: float, tolerance: float = FX_TOLERANCE
) -> dict:
    """
    Compare one Yahoo FX rate against the ECB reference rate, via the free
    Frankfurter API (no key required).

    A smoke alarm, not a fire engine. Returns a dict; never raises, because a
    failed cross-check must not stop a back-test - it just gets reported in the
    data-quality tab.
    """
    currency = currency.upper()
    out = {"currency": currency, "ok": None, "note": "", "yahoo": yahoo_rate, "ecb": None}
    if currency == "SEK":
        out.update(ok=True, ecb=1.0, note="SEK needs no conversion")
        return out

    day = pd.Timestamp(on_date).strftime("%Y-%m-%d")
    try:
        ecb_rate = _frankfurter_rate(currency, day)
    except Exception as exc:  # noqa: BLE001
        out["note"] = f"cross-check unavailable ({exc})"
        return out

    diff = abs(yahoo_rate - ecb_rate) / ecb_rate
    out["ecb"] = ecb_rate
    out["ok"] = diff <= tolerance
    out["note"] = f"difference {diff:.3%}" + ("" if out["ok"] else "  <-- INVESTIGATE")
    return out


def ecb_cross_check_window(currency: str, rates: pd.Series, days: int = 10) -> dict:
    """
    The same comparison over the last `days` days, reported as a median.

    This is the version to trust. Frankfurter's time-series endpoint returns the
    whole range in one request, so this costs no more than the single-day check,
    and the median tells you whether the FX series is systematically off rather
    than whether one particular afternoon was choppy.
    """
    import requests

    currency = currency.upper()
    out = {"currency": currency, "ok": None, "note": "", "n_days": 0,
           "median_diff": None, "max_diff": None}
    if currency == "SEK":
        out.update(ok=True, note="SEK needs no conversion")
        return out

    tail = rates.dropna().iloc[-days:]
    if tail.empty:
        out["note"] = "no Yahoo rates to compare"
        return out

    start = tail.index[0].strftime("%Y-%m-%d")
    end = tail.index[-1].strftime("%Y-%m-%d")
    try:
        resp = requests.get(
            f"https://api.frankfurter.dev/v1/{start}..{end}",
            params={"base": currency, "symbols": "SEK"},
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()["rates"]
    except Exception as exc:  # noqa: BLE001
        out["note"] = f"cross-check unavailable ({exc})"
        return out

    ecb = pd.Series(
        {pd.Timestamp(d): float(v["SEK"]) for d, v in payload.items()}
    ).sort_index()
    common = tail.index.intersection(ecb.index)
    if len(common) == 0:
        out["note"] = "no overlapping days (ECB publishes on working days only)"
        return out

    diff = ((tail.loc[common] - ecb.loc[common]).abs() / ecb.loc[common])
    out.update(
        n_days=len(common),
        median_diff=float(diff.median()),
        max_diff=float(diff.max()),
    )
    out["ok"] = out["median_diff"] <= FX_TOLERANCE
    out["note"] = (
        f"median {out['median_diff']:.3%}, worst {out['max_diff']:.3%}, "
        f"over {out['n_days']} days"
        + ("" if out["ok"] else "  <-- INVESTIGATE")
    )
    return out


# --------------------------------------------------------------------------
# Batched download: keep a whole ticker set up to date
# --------------------------------------------------------------------------

CHUNK_SIZE = 200
DEFAULT_YEARS = 4          # the risk section needs 200 weeks of history
MINOR_UNIT_SUFFIXES = (".L", ".JO", ".TA")   # London pence, SA cents, Israeli agorot
_US_EASTERN = ZoneInfo("America/New_York")
_US_CLOSE = (16, 0)


@dataclass
class FetchResult:
    rows_added: dict[str, int] = field(default_factory=dict)   # new bars per stored ticker
    failed: dict[str, str] = field(default_factory=dict)       # ticker -> why nothing was stored
    refetched: list[str] = field(default_factory=list)         # full history re-downloaded after a dividend/split


Downloader = Callable[[list, str, str], pd.DataFrame]
MetaLookup = Callable[[str], dict]


def _download_batch(tickers: list, start: str, end: str) -> pd.DataFrame:
    """One `yf.download` call for many tickers; `end` is inclusive here."""
    yf = _import_yfinance()
    return yf.download(
        list(tickers),
        start=start,
        end=(pd.Timestamp(end) + pd.Timedelta(1, "D")).strftime("%Y-%m-%d"),  # yfinance end is exclusive
        auto_adjust=False,
        actions=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )


def _fetch_metadata(ticker: str) -> dict:
    """Yahoo's chart metadata (currency, names) for one ticker, via a tiny history call."""
    yf = _import_yfinance()
    tk = yf.Ticker(ticker)
    tk.history(period="5d")
    return dict(getattr(tk, "history_metadata", {}) or {})


def _download_with_retries(download: Downloader, tickers: list, start: str, end: str, sleep) -> pd.DataFrame:
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return download(tickers, start, end)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        if attempt < MAX_ATTEMPTS:
            sleep(POLITE_DELAY_SECONDS * attempt * 2)
    raise DataError(f"download failed after {MAX_ATTEMPTS} attempts ({last_error})")


_RENAMED = {"Close": "close", "Adj Close": "adj_close", "Volume": "volume", "Dividends": "dividends",
            "Stock Splits": "splits"}


def _split_download(data: pd.DataFrame | None, tickers: list) -> dict[str, pd.DataFrame]:
    """Per-ticker frames (close, adj_close, volume, dividends) from one `yf.download` result."""
    if data is None or data.empty:
        return {}
    multi = isinstance(data.columns, pd.MultiIndex)
    out = {}
    for ticker in tickers:
        if multi:
            if ticker not in data.columns.get_level_values(0):
                continue
            frame = data[ticker]
        elif len(tickers) == 1:
            frame = data
        else:
            continue
        if "Close" not in frame.columns:
            continue
        # Dates where other tickers traded but this one did not come back as NaN rows.
        frame = frame.dropna(subset=["Close"])
        if frame.empty:
            continue
        frame = frame[[c for c in _RENAMED if c in frame.columns]].rename(columns=_RENAMED)
        index = pd.DatetimeIndex(frame.index)
        if index.tz is not None:
            index = index.tz_localize(None)
        frame.index = index.normalize()
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        for column in ("dividends", "splits"):
            if column in frame.columns:
                frame[column] = frame[column].fillna(0.0)
        out[ticker] = frame
    return out


def _as_utc(now: datetime | None) -> datetime:
    now = now or datetime.now(timezone.utc)
    return now if now.tzinfo else now.replace(tzinfo=timezone.utc)


def fetch_many(
    tickers: Iterable[str],
    *,
    since=None,
    download: Downloader | None = None,
    now: datetime | None = None,
    db_path: Path | str | None = None,
    lookup_meta: MetaLookup | None = None,
    chunk_size: int = CHUNK_SIZE,
    sleep: Callable[[float], None] | None = None,
) -> FetchResult:
    """
    Bring the store up to date for `tickers` with as few Yahoo calls as possible.

    Incremental: a ticker the store already has (it has a `fetch_log` window)
    is fetched from its window end; a new one from `since` (default: four
    years back). An explicit `since` earlier than the stored window start also
    widens the window. Tickers are sorted by start date and cut into chunks of
    `chunk_size`, one `yf.download` per chunk starting at the chunk's earliest
    date; a ticker that needs less just re-writes bars it already has.

    Yahoo back-adjusts history: after a dividend every earlier `Adj Close`
    changes, after a split every earlier price and dividend does. So when the
    new bars of a ticker the store already has contain a dividend or a split,
    nothing of that ticker is written in the first pass; it is queued and, after
    the normal chunks, downloaded again from its window start in chunks of its
    own, overwriting the old rows (`FetchResult.refetched`). If that fails the
    old rows and window stay as they were, the ticker is listed in `failed`, and
    the next run finds the event again.

    A chunk that still fails after the retries marks all of its tickers as
    failed and the next chunk carries on. A ticker with no data is listed in
    `failed`, never fatal, and never gets a `fetch_log` entry, so the next run
    asks for the same range again.

    `download(tickers, start, end)` returns the `yf.download(group_by="ticker")`
    layout with `end` inclusive; `lookup_meta(ticker)` returns Yahoo's chart
    metadata (needed for minor-unit exchanges). Both exist so tests never touch
    the network.
    """
    download = download or _download_batch
    lookup_meta = lookup_meta or _fetch_metadata
    sleep = sleep or time.sleep
    tickers = list(dict.fromkeys(t.strip() for t in tickers if t and t.strip()))
    result = FetchResult()
    if not tickers:
        return result

    now_ny = _as_utc(now).astimezone(_US_EASTERN)
    today = now_ny.date()
    market_closed = (now_ny.hour, now_ny.minute) >= _US_CLOSE
    since_iso = store.to_iso(since) if since is not None else store.to_iso(
        pd.Timestamp(today) - pd.DateOffset(years=DEFAULT_YEARS)
    )

    starts, windows, instruments, previous_last = {}, {}, {}, {}
    with store.connect(db_path) as conn:
        for ticker in tickers:
            window = store.covered_range(conn, ticker)
            windows[ticker] = window
            starts[ticker] = since_iso if window is None or since_iso < window[0] else window[1]
            instruments[ticker] = store.read_instrument(conn, ticker)
            previous_last[ticker] = store.last_date(conn, ticker)

    queue: dict[str, str] = {}      # ticker -> window start to refetch from
    shared = dict(
        instruments=instruments, previous_last=previous_last, today=today,
        market_closed=market_closed, db_path=db_path, lookup_meta=lookup_meta,
    )
    _run_chunks(result, tickers, starts, download, chunk_size, sleep,
                windows=windows, queue=queue, **shared)

    if queue:
        _run_chunks(result, list(queue), queue, download, chunk_size, sleep,
                    windows=windows, queue=None, **shared)
        for ticker in queue:
            if ticker in result.rows_added:
                result.refetched.append(ticker)
            else:
                reason = result.failed.get(ticker, "no data returned")
                result.failed[ticker] = (
                    f"history needs a full refetch after a dividend/split ({reason}); old rows kept"
                )
    return result


def _run_chunks(result, tickers, starts, download, chunk_size, sleep, *, windows, queue, today, **shared) -> None:
    order = sorted(tickers, key=lambda t: (starts[t], t))
    for number, first in enumerate(range(0, len(order), chunk_size)):
        chunk = order[first:first + chunk_size]
        if number:
            sleep(POLITE_DELAY_SECONDS)
        chunk_start = min(starts[t] for t in chunk)
        try:
            data = _download_with_retries(download, chunk, chunk_start, today.isoformat(), sleep)
        except DataError as exc:
            result.failed.update({t: str(exc) for t in chunk})
            continue

        frames = _split_download(data, chunk)
        for ticker in chunk:
            if ticker not in frames:
                result.failed[ticker] = "no data returned"
        _store_chunk(
            result, {t: frames[t] for t in chunk if t in frames},
            starts=starts, windows=windows, queue=queue, today=today, **shared,
        )


def _has_corporate_action(new_bars: pd.DataFrame) -> bool:
    if "dividends" in new_bars.columns and (new_bars["dividends"] > 0).any():
        return True
    if "splits" in new_bars.columns:
        return bool((~new_bars["splits"].isin([0.0, 1.0])).any())
    return False


def _price_divisor(ticker: str, row: dict | None, lookup_meta: MetaLookup) -> tuple[float, dict | None]:
    """
    Divisor for this ticker's prices, plus a new instruments row to save if we had to look it up.

    `yf.download` gives no currency, so a pence-quoted London line can only be told
    from a dollar-quoted one by asking Yahoo once. The answer is saved as an
    instruments row, which is also why the next run makes no lookup.
    """
    if row is not None:
        return float(row.get("price_divisor") or 1.0), None
    if not ticker.upper().endswith(MINOR_UNIT_SUFFIXES):
        return 1.0, None
    meta_row = _instrument_meta(ticker, lookup_meta(ticker))
    return float(meta_row["price_divisor"]), meta_row


def _store_chunk(
    result: FetchResult,
    frames: dict[str, pd.DataFrame],
    *,
    starts: dict,
    windows: dict,
    queue: dict[str, str] | None,
    instruments: dict,
    previous_last: dict,
    today: date,
    market_closed: bool,
    db_path,
    lookup_meta: MetaLookup,
) -> None:
    """
    Write one chunk. With a `queue` (the first pass), a ticker the store already
    had whose new bars hold a dividend or split is queued instead of written.
    """
    prepared = {}
    for ticker, frame in frames.items():
        # A bar dated today is still moving until the US close (F5): leave it out
        # and end the logged window at the last complete bar, so the next run asks again.
        if not market_closed:
            frame = frame[frame.index.date != today]
        before = previous_last[ticker]

        if queue is not None and windows[ticker] is not None:
            new_bars = frame if before is None else frame[frame.index > pd.Timestamp(before)]
            if _has_corporate_action(new_bars):
                queue[ticker] = windows[ticker][0]
                continue

        try:
            divisor, new_meta = _price_divisor(ticker, instruments[ticker], lookup_meta)
        except Exception as exc:  # noqa: BLE001
            # Without the currency we cannot know whether the quote is in pence.
            result.failed[ticker] = f"currency lookup failed ({exc}); nothing stored"
            continue
        frame = frame.copy()
        if divisor != 1.0:
            for col in ("close", "adj_close", "dividends"):
                if col in frame.columns:
                    frame[col] = frame[col] / divisor
        prepared[ticker] = (frame, new_meta)

    with store.connect(db_path) as conn:
        for ticker, (frame, new_meta) in prepared.items():
            before = previous_last[ticker]
            last_stored = max([d for d in (before, store.to_iso(frame.index[-1]) if len(frame) else None) if d],
                              default=None)
            if last_stored is None:
                result.failed[ticker] = "only today's unfinished bar was returned"
                continue

            if new_meta is not None:
                store.upsert_instrument(conn, ticker, new_meta)
            bars = frame[[c for c in store.BAR_COLUMNS if c in frame.columns]]
            store.upsert_prices(conn, ticker, bars)
            if "dividends" in frame.columns:
                store.upsert_dividends(conn, ticker, frame["dividends"])
            if ticker.endswith("=X"):
                store.upsert_fx(conn, ticker, frame["close"])
            store.note_fetch(conn, ticker, starts[ticker], last_stored)

            result.rows_added[ticker] = int(
                len(frame) if before is None else (frame.index > pd.Timestamp(before)).sum()
            )
