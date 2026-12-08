"""
The shared SQLite price store: prices, dividends, FX rates and instrument metadata.

Why this exists: Yahoo rate-limits free users. Without a store you would
re-download five years of daily data every time you nudged a slider, and you
would be blocked within an afternoon. The store also means a bad Yahoo day
does not erase data you already have. Every investor tool reads and writes the
same file (`data/investor/prices.db`), so a price is fetched once, not once per
tool.

The design is deliberately simple. Everything is keyed by (ticker, date), so
re-fetching an overlapping range just overwrites the same rows - it can never
produce duplicates. A separate `fetch_log` table remembers which date RANGES
have been asked for, which is what lets us tell the difference between:

    "there is no row for 2024-06-21 because the market was closed"      (fine)
    "there is no row for 2024-06-21 because we never fetched that week" (not fine)

Without that distinction the store would happily serve you a portfolio with a
silent hole in it.

The file runs in journal mode DELETE with a 30 s busy timeout: a reader and a
writer wait for each other instead of failing, and when no write is running the
file on disk is complete, so a plain copy of it is a valid database. Scheduled
runs rely on that (see stage.py).
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from core.paths import investor_dir

from . import stage

BUSY_TIMEOUT_S = 30
BAR_COLUMNS = ["close", "adj_close", "volume"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS instruments (
    ticker      TEXT PRIMARY KEY,
    name        TEXT,
    exchange    TEXT,
    currency    TEXT,
    quote_type  TEXT,
    -- 100 when Yahoo quotes the instrument in a minor unit (London pence).
    -- Prices are stored ALREADY divided by this, so everything in `prices` is
    -- in major units of `currency`. Kept only so the app can show what it did.
    price_divisor REAL DEFAULT 1,
    updated_at  TEXT
);

CREATE TABLE IF NOT EXISTS prices (
    ticker      TEXT NOT NULL,
    date        TEXT NOT NULL,
    close       REAL NOT NULL,
    volume      REAL,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS adj_close (
    ticker      TEXT NOT NULL,
    date        TEXT NOT NULL,
    adj_close   REAL NOT NULL,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS dividends (
    ticker      TEXT NOT NULL,
    date        TEXT NOT NULL,
    amount      REAL NOT NULL,
    PRIMARY KEY (ticker, date)
);

CREATE TABLE IF NOT EXISTS fx (
    pair        TEXT NOT NULL,
    date        TEXT NOT NULL,
    rate        REAL NOT NULL,
    PRIMARY KEY (pair, date)
);

-- Which ranges we have actually requested, per key ('VOLV-B.ST', 'USDSEK=X', ...)
CREATE TABLE IF NOT EXISTS fetch_log (
    key         TEXT PRIMARY KEY,
    start       TEXT NOT NULL,
    end         TEXT NOT NULL,
    updated_at  TEXT
);
"""


def default_path() -> Path:
    """
    Resolved at call time so a changed FINANCE_HUB_DATA is always honoured.

    A scheduled run that did `stage-in` on this machine gets its staged copy
    instead of the file on the (SQLite-hostile) mount, until stage-out marks
    its pointer "out".
    """
    return stage.staged_path() or investor_dir("prices.db")


def to_iso(value) -> str:
    """Normalise any date-ish thing to an ISO 'YYYY-MM-DD' string."""
    if isinstance(value, str):
        return value[:10]
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _migrate(conn: sqlite3.Connection) -> None:
    # `prices.volume` arrived after the back-tester's first cache.db; CREATE TABLE
    # IF NOT EXISTS leaves an old table alone, so add the column in place.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(prices)")}
    if "volume" not in columns:
        conn.execute("ALTER TABLE prices ADD COLUMN volume REAL")


@contextmanager
def connect(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Open the store, creating the file and tables on first use; commits on exit."""
    path = Path(db_path) if db_path is not None else default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=BUSY_TIMEOUT_S)
    try:
        conn.execute("PRAGMA journal_mode=DELETE")  # also switches a file an older version left in WAL mode
        conn.executescript(SCHEMA)
        _migrate(conn)
        yield conn
        conn.commit()
    finally:
        conn.close()


# --------------------------------------------------------------------------
# What do we already have?
# --------------------------------------------------------------------------

def covered_range(conn: sqlite3.Connection, key: str) -> tuple[str, str] | None:
    """Return the (start, end) range already fetched for `key`, or None."""
    row = conn.execute(
        "SELECT start, end FROM fetch_log WHERE key = ?", (key,)
    ).fetchone()
    return (row[0], row[1]) if row else None


def missing_range(
    conn: sqlite3.Connection, key: str, start, end
) -> tuple[str, str] | None:
    """
    Work out what still needs downloading for `key` over [start, end].

    Returns None if the store already covers the whole request, otherwise the
    range to fetch. We keep one contiguous window per key and simply widen it -
    fetching a little more than strictly necessary is far cheaper than tracking
    a set of disjoint intervals, and it keeps the store impossible to corrupt.
    """
    start, end = to_iso(start), to_iso(end)
    have = covered_range(conn, key)
    if have is None:
        return (start, end)
    have_start, have_end = have
    if have_start <= start and have_end >= end:
        return None
    return (min(start, have_start), max(end, have_end))


def note_fetch(conn: sqlite3.Connection, key: str, start, end) -> None:
    """Record that [start, end] has now been fetched for `key`."""
    start, end = to_iso(start), to_iso(end)
    have = covered_range(conn, key)
    if have:
        start, end = min(start, have[0]), max(end, have[1])
    conn.execute(
        "INSERT INTO fetch_log (key, start, end, updated_at) VALUES (?, ?, ?, datetime('now')) "
        "ON CONFLICT(key) DO UPDATE SET start=excluded.start, end=excluded.end, "
        "updated_at=excluded.updated_at",
        (key, start, end),
    )


def last_date(conn: sqlite3.Connection, key: str) -> str | None:
    """Date of the newest stored bar (or FX rate) for `key`, or None."""
    row = conn.execute(
        "SELECT MAX(d) FROM ("
        "SELECT MAX(date) AS d FROM prices WHERE ticker = ? "
        "UNION ALL SELECT MAX(date) FROM fx WHERE pair = ?)",
        (key, key),
    ).fetchone()
    return row[0]


def last_fetch_at(conn: sqlite3.Connection, keys: Iterable[str]) -> str | None:
    """
    Oldest fetch time among `keys` as SQLite wrote it: UTC, 'YYYY-MM-DD HH:MM:SS'.

    None when any key was never fetched (or there are no keys), because a set
    that is partly missing is not fresh as a whole.
    """
    stamps = []
    for key in keys:
        row = conn.execute(
            "SELECT updated_at FROM fetch_log WHERE key = ?", (key,)
        ).fetchone()
        if row is None or row[0] is None:
            return None
        stamps.append(row[0])
    return min(stamps) if stamps else None


def last_fetch_date(conn: sqlite3.Connection, keys: Iterable[str]) -> str | None:
    """The UTC date part of `last_fetch_at`: the freshness of the stalest key."""
    stamp = last_fetch_at(conn, keys)
    return stamp[:10] if stamp else None


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------

def _clean(value) -> float | None:
    return None if pd.isna(value) else float(value)


def upsert_instrument(conn: sqlite3.Connection, ticker: str, meta: dict) -> None:
    conn.execute(
        "INSERT INTO instruments (ticker, name, exchange, currency, quote_type, price_divisor, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(ticker) DO UPDATE SET name=excluded.name, exchange=excluded.exchange, "
        "currency=excluded.currency, quote_type=excluded.quote_type, "
        "price_divisor=excluded.price_divisor, updated_at=excluded.updated_at",
        (
            ticker,
            meta.get("name"),
            meta.get("exchange"),
            meta.get("currency"),
            meta.get("quote_type"),
            float(meta.get("price_divisor", 1.0)),
        ),
    )


def upsert_prices(conn: sqlite3.Connection, ticker: str, frame: pd.DataFrame) -> None:
    """
    Store a date-indexed frame with any of the columns close, adj_close, volume.

    Each column is written on its own: a date with an adj_close but no close
    still gets its adj_close row. Volume rides on the close row (a bar needs a
    close), and a missing volume never overwrites one already stored.
    """
    if frame is None or frame.empty:
        return

    if "close" in frame.columns:
        rows = []
        for ix, close in frame["close"].dropna().items():
            volume = _clean(frame["volume"][ix]) if "volume" in frame.columns else None
            rows.append((ticker, to_iso(ix), float(close), volume))
        conn.executemany(
            "INSERT INTO prices (ticker, date, close, volume) VALUES (?, ?, ?, ?) "
            "ON CONFLICT(ticker, date) DO UPDATE SET close=excluded.close, "
            "volume=COALESCE(excluded.volume, prices.volume)",
            rows,
        )

    if "adj_close" in frame.columns:
        conn.executemany(
            "INSERT INTO adj_close (ticker, date, adj_close) VALUES (?, ?, ?) "
            "ON CONFLICT(ticker, date) DO UPDATE SET adj_close=excluded.adj_close",
            [(ticker, to_iso(ix), float(v)) for ix, v in frame["adj_close"].dropna().items()],
        )


def upsert_dividends(conn: sqlite3.Connection, ticker: str, series: pd.Series) -> None:
    """Store the positive amounts of a date-indexed series (zeros mean 'no dividend')."""
    rows = [(ticker, to_iso(ix), float(v)) for ix, v in series[series > 0].items()]
    conn.executemany(
        "INSERT INTO dividends (ticker, date, amount) VALUES (?, ?, ?) "
        "ON CONFLICT(ticker, date) DO UPDATE SET amount=excluded.amount",
        rows,
    )


def upsert_fx(conn: sqlite3.Connection, pair: str, series: pd.Series) -> None:
    rows = [(pair, to_iso(ix), float(v)) for ix, v in series.dropna().items()]
    conn.executemany(
        "INSERT INTO fx (pair, date, rate) VALUES (?, ?, ?) "
        "ON CONFLICT(pair, date) DO UPDATE SET rate=excluded.rate",
        rows,
    )


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------

def _series(conn, sql: str, params: tuple, name: str) -> pd.Series:
    df = pd.read_sql_query(sql, conn, params=params, parse_dates=["date"])
    if df.empty:
        return pd.Series(dtype="float64", name=name)
    return df.set_index("date").iloc[:, 0].rename(name).sort_index()


def read_instrument(conn: sqlite3.Connection, ticker: str) -> dict | None:
    row = conn.execute(
        "SELECT ticker, name, exchange, currency, quote_type, price_divisor "
        "FROM instruments WHERE ticker = ?",
        (ticker,),
    ).fetchone()
    if not row:
        return None
    return {
        "ticker": row[0],
        "name": row[1],
        "exchange": row[2],
        "currency": row[3],
        "quote_type": row[4],
        "price_divisor": row[5] if row[5] else 1.0,
    }


def bars_on(conn: sqlite3.Connection, ticker: str, start, end) -> pd.DataFrame:
    """
    close, adj_close and volume for one ticker, indexed by date.

    close/volume live in `prices` and adj_close in its own table, so the two
    are joined on date (outer): a date present in only one of them keeps its
    value and the other columns are NaN rather than the row being dropped.
    """
    params = (ticker, to_iso(start), to_iso(end))
    prices = pd.read_sql_query(
        "SELECT date, close, volume FROM prices WHERE ticker = ? AND date BETWEEN ? AND ?",
        conn, params=params, parse_dates=["date"],
    ).set_index("date")
    adj = pd.read_sql_query(
        "SELECT date, adj_close FROM adj_close WHERE ticker = ? AND date BETWEEN ? AND ?",
        conn, params=params, parse_dates=["date"],
    ).set_index("date")
    frame = prices.join(adj, how="outer").reindex(columns=BAR_COLUMNS).astype("float64")
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    return frame.sort_index()


def read_bars(
    tickers: Iterable[str], start, end, db_path: Path | str | None = None
) -> dict[str, pd.DataFrame]:
    """One frame per ticker (close, adj_close, volume); empty if nothing is stored."""
    with connect(db_path) as conn:
        return {t: bars_on(conn, t, start, end) for t in tickers}


def read_dividends(conn: sqlite3.Connection, ticker: str, start, end) -> pd.Series:
    return _series(
        conn,
        "SELECT date, amount FROM dividends WHERE ticker = ? AND date BETWEEN ? AND ? ORDER BY date",
        (ticker, to_iso(start), to_iso(end)),
        ticker,
    )


def fx_on(conn: sqlite3.Connection, pair: str, start, end) -> pd.Series:
    return _series(
        conn,
        "SELECT date, rate FROM fx WHERE pair = ? AND date BETWEEN ? AND ? ORDER BY date",
        (pair, to_iso(start), to_iso(end)),
        pair,
    )


def read_fx(pair: str, start, end, db_path: Path | str | None = None) -> pd.Series:
    with connect(db_path) as conn:
        return fx_on(conn, pair, start, end)
