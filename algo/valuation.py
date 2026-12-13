"""
Valuation bands: is a stock cheap or rich against its own history?

For a short watchlist of businesses you know, the multiple (P/E on trailing
twelve-month EPS, or P/B) is placed in its own trailing range every day:

- percentile: share of the last `window_years` of daily multiples at or below today's
- cheap below `buy_below` (default the 20th percentile), rich above `sell_above` (80th)
- implied prices: the multiples at those two percentiles times today's EPS (or book
  value per share). EPS only changes on report days, so between reports the band is a
  fixed buy price and sell price that a broker price alert can watch.

Point in time. EPS comes from a CSV you keep (see `read_fundamentals`); each figure is
used from its report date, never from its period end, and a restated period replaces
the old figure only from the restatement's report date. The band uses only the
trailing window, never the full sample, so a backtest can't see the future range.

Prices are Yahoo's close: split-adjusted but not dividend-adjusted, which is what a
P/E is quoted on. Enter EPS in today's share count terms (after splits), in the
currency the stock is quoted in.

Value trap check. A low multiple can mean the market expects earnings to fall. Every
row carries the TTM EPS change against a year earlier; a cheap reading with EPS down
more than `trap_eps_drop` is flagged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MULTIPLES = {"pe": "eps", "pb": "bvps"}


@dataclass
class BandSettings:
    window_years: float = 5.0
    min_years: float = 3.0
    buy_below: float = 0.20
    sell_above: float = 0.80
    trap_eps_drop: float = 0.10
    stale_days: int = 135   # a quarter plus the usual reporting lag; later = a report is missing

    @classmethod
    def from_config(cls, cfg: dict) -> BandSettings:
        fields = cls.__dataclass_fields__
        settings = cls(**{k: v for k, v in cfg.items() if k in fields})
        if not 0 < settings.buy_below < settings.sell_above < 1:
            raise ValueError("Need 0 < buy_below < sell_above < 1.")
        if settings.min_years > settings.window_years:
            raise ValueError("min_years can't be longer than window_years.")
        return settings

    @property
    def window_days(self) -> int:
        return round(self.window_years * TRADING_DAYS)

    @property
    def min_days(self) -> int:
        return round(self.min_years * TRADING_DAYS)


# --- the EPS file -----------------------------------------------------------

def read_fundamentals(path: Path | str) -> pd.DataFrame:
    """
    The CSV of reported figures. Lines starting with # are comments. Columns:

        ticker, period_end, report_date, eps[, months][, bvps]

    - one row per reported period; `eps` is that period's EPS (not cumulative year to date)
    - months: 3 for a quarter (default), 12 for a full year. A year row lets you enter
      older history as annual figures only.
    - bvps: optional book value per share at period end (needed for `multiple: pb`)
    - a restatement is a second row for the same period with a later report_date
    """
    rows = pd.read_csv(path, comment="#", skipinitialspace=True)
    rows.columns = [c.strip().lower() for c in rows.columns]
    missing = {"ticker", "period_end", "report_date", "eps"} - set(rows.columns)
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    return clean_fundamentals(rows, source=str(path))


def clean_fundamentals(rows: pd.DataFrame, source: str = "fundamentals") -> pd.DataFrame:
    rows = rows.copy()
    rows["ticker"] = rows["ticker"].astype(str).str.strip()
    for col in ("period_end", "report_date"):
        rows[col] = pd.to_datetime(rows[col])
    rows["eps"] = pd.to_numeric(rows["eps"], errors="coerce")
    rows["months"] = pd.to_numeric(rows["months"], errors="coerce").fillna(3).astype(int) if "months" in rows else 3
    if "bvps" in rows:
        rows["bvps"] = pd.to_numeric(rows["bvps"], errors="coerce")
    else:
        rows["bvps"] = np.nan
    bad = rows[~rows["months"].isin([3, 12])]
    if len(bad):
        raise ValueError(f"{source}: months must be 3 or 12, got {bad[['ticker', 'period_end', 'months']].to_dict('records')}")
    early = rows[rows["report_date"] < rows["period_end"]]
    if len(early):
        raise ValueError(f"{source}: report_date before period_end in {early[['ticker', 'period_end']].to_dict('records')}")
    return rows.sort_values(["ticker", "report_date", "period_end"]).reset_index(drop=True)


def _known(rows: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Figures public on `as_of`: the latest report of each (period_end, months)."""
    known = rows[rows["report_date"] <= as_of]
    return known.sort_values("report_date").groupby(["period_end", "months"], as_index=False).last()


def _ttm_ending(known: pd.DataFrame, period_end: pd.Timestamp) -> float:
    """TTM EPS for the twelve months ending `period_end`: a full-year row, else four quarters."""
    year = known[(known["months"] == 12) & (known["period_end"] == period_end)]
    if len(year):
        return float(year["eps"].iloc[-1])
    q = known[(known["months"] == 3) & (known["period_end"] <= period_end)
              & (known["period_end"] > period_end - pd.DateOffset(months=12))]
    if len(q) != 4 or q["eps"].isna().any():
        return np.nan
    return float(q["eps"].sum())


def _latest_ttm(known: pd.DataFrame) -> tuple[float, pd.Timestamp | None]:
    """The most recent TTM EPS that can be built, and the period it ends. When history is
    entered as full years and quarters start later, the last full year stands until four
    quarters exist."""
    for end in sorted(known["period_end"].unique(), reverse=True):
        value = _ttm_ending(known, pd.Timestamp(end))
        if pd.notna(value):
            return value, pd.Timestamp(end)
    return np.nan, None


def per_share_events(rows: pd.DataFrame) -> pd.DataFrame:
    """
    One row per report date of one ticker: what was known after that report.
    Columns: period_end (latest period reported), eps (latest TTM), eps_prev (TTM
    for the twelve months ending a year before that, as known then), bvps (latest
    book value per share).
    """
    out = {}
    for day in sorted(rows["report_date"].unique()):
        known = _known(rows, day)
        eps, ttm_end = _latest_ttm(known)
        eps_prev = np.nan
        if ttm_end is not None:
            target = ttm_end - pd.DateOffset(months=12)
            near = known.loc[(known["period_end"] - target).abs() <= pd.Timedelta(days=10), "period_end"]
            if len(near):
                eps_prev = _ttm_ending(known, near.max())
        books = known.dropna(subset=["bvps"]).sort_values("period_end")
        out[day] = {
            "period_end": known["period_end"].max(),
            "eps": eps,
            "eps_prev": eps_prev,
            "bvps": float(books["bvps"].iloc[-1]) if len(books) else np.nan,
        }
    return pd.DataFrame.from_dict(out, orient="index")


def per_share_daily(events: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """The event table carried forward to every trading day (a report counts from its own date)."""
    if events.empty:
        return pd.DataFrame(index=index, columns=["period_end", "eps", "eps_prev", "bvps"], dtype=float)
    return events.reindex(events.index.union(index)).ffill().reindex(index)


# --- bands --------------------------------------------------------------------

def bands(close: pd.Series, per_share: pd.Series, settings: BandSettings) -> pd.DataFrame:
    """
    Daily multiple, its trailing percentile and the implied prices. NaN while the
    per-share figure is missing or not positive (a P/E on a loss means nothing), and
    until the window holds `min_years` of valid multiples.
    """
    per_share = per_share.reindex(close.index)
    multiple = (close / per_share).where(per_share > 0)
    roll = multiple.rolling(settings.window_days, min_periods=settings.min_days)
    pct = roll.rank(pct=True).where(multiple.notna())
    q_low = roll.quantile(settings.buy_below)
    q_high = roll.quantile(settings.sell_above)
    return pd.DataFrame({
        "close": close,
        "per_share": per_share,
        "multiple": multiple,
        "pct": pct,
        "q_low": q_low,
        "q_high": q_high,
        "buy_price": q_low * per_share,
        "sell_price": q_high * per_share,
    })


def zone(pct: float, settings: BandSettings) -> str:
    if pd.isna(pct):
        return "n/a"
    if pct < settings.buy_below:
        return "cheap"
    if pct > settings.sell_above:
        return "rich"
    return "neutral"


def hold_states(pct: pd.DataFrame, buy_below: float, sell_above: float) -> pd.DataFrame:
    """
    In or out, with hysteresis: in once the percentile drops below `buy_below`, out
    once it rises above `sell_above`, unchanged in between and while it is NaN.
    Starts out. Uses only the percentile up to each day.
    """
    signal = pd.DataFrame(np.nan, index=pct.index, columns=pct.columns)
    signal[pct < buy_below] = 1.0
    signal[pct > sell_above] = 0.0
    return signal.ffill().fillna(0.0).astype(bool)


# --- the watchlist ------------------------------------------------------------

@dataclass
class StockBands:
    ticker: str
    multiple: str
    table: pd.DataFrame      # bands() plus eps, eps_prev, period_end
    currency: str = ""


def stock_bands(ticker: str, close: pd.Series, rows: pd.DataFrame, multiple: str,
                settings: BandSettings, currency: str = "") -> StockBands:
    if multiple not in MULTIPLES:
        raise ValueError(f"{ticker}: multiple {multiple!r}; use one of {sorted(MULTIPLES)}")
    daily = per_share_daily(per_share_events(rows), close.index)
    table = bands(close, daily[MULTIPLES[multiple]].astype(float), settings)
    table["eps"] = daily["eps"].astype(float)
    table["eps_prev"] = daily["eps_prev"].astype(float)
    table["period_end"] = pd.to_datetime(daily["period_end"])
    return StockBands(ticker, multiple, table, currency)


def flags(row: pd.Series, settings: BandSettings, as_of: pd.Timestamp, history_days: int) -> list[str]:
    out = []
    growth = row["eps"] / row["eps_prev"] - 1 if row["eps_prev"] > 0 else np.nan
    if zone(row["pct"], settings) == "cheap" and (pd.isna(growth) or growth < -settings.trap_eps_drop):
        out.append("EPS falling: possible trap" if pd.notna(growth) else "no EPS a year back: check the trend")
    if pd.isna(row["period_end"]):
        out.append("no EPS yet")
    elif (as_of - row["period_end"]).days > settings.stale_days:
        out.append(f"last period {row['period_end'].date()}: report missing from the file?")
    if pd.notna(row["per_share"]) and row["per_share"] <= 0:
        out.append("negative earnings")
    if history_days < settings.min_days:
        out.append(f"only {history_days / TRADING_DAYS:.1f} years of multiples (need {settings.min_years:g})")
    return out


def status(stocks: list[StockBands], settings: BandSettings) -> pd.DataFrame:
    """One row per stock as of its last price."""
    out = []
    for s in stocks:
        last = s.table.iloc[-1]
        as_of = s.table.index[-1]
        growth = last["eps"] / last["eps_prev"] - 1 if last["eps_prev"] > 0 else np.nan
        out.append({
            "ticker": s.ticker,
            "date": as_of.date(),
            "price": last["close"],
            "multiple": s.multiple.upper(),
            "value": last["multiple"],
            "pct": last["pct"],
            "zone": zone(last["pct"], settings),
            "band": (f"{last['q_low']:.1f}-{last['q_high']:.1f}" if pd.notna(last["q_low"]) else ""),
            "buy_below": last["buy_price"],
            "sell_above": last["sell_price"],
            "ttm_eps": last["eps"],
            "eps_1y": growth,
            "flags": "; ".join(flags(last, settings, as_of, int(s.table["multiple"].notna().sum()))),
        })
    return pd.DataFrame(out)


def format_status(table: pd.DataFrame) -> str:
    def num(v, fmt):
        return "" if pd.isna(v) else format(v, fmt)

    rows = [[r.ticker, str(r.date), num(r.price, ",.2f"), r.multiple, num(r.value, ".1f"), num(r.pct, ".0%"), r.zone,
             r.band, num(r.buy_below, ",.2f"), num(r.sell_above, ",.2f"), num(r.ttm_eps, ".2f"), num(r.eps_1y, "+.0%")]
            for r in table.itertuples()]
    header = ["ticker", "date", "price", "mult", "now", "pctile", "zone", "p20-p80", "buy below", "sell above", "TTM EPS", "EPS 1y"]
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    left = {0, 1, 3, 6, 7}
    line = lambda r: "  ".join(c.ljust(w) if i in left else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True)))  # noqa: E731
    lines = [line(header)] + [line(r) for r in rows]
    notes = [f"  {r.ticker}: {r.flags}" for r in table.itertuples() if r.flags]
    return "\n".join(lines + (["", "Flags:", *notes] if notes else []))


# --- does cheap lead to better returns? ----------------------------------------

def zone_returns(stocks: list[StockBands], total_return: pd.DataFrame, settings: BandSettings,
                 horizon_days: int = TRADING_DAYS) -> pd.DataFrame:
    """
    Pooled over stocks, sampled at month ends: the next `horizon_days` total return by
    zone on the sample day, raw and minus that stock's own average over all samples
    (so a stock that is often cheap and also grew fast doesn't count as evidence).
    Samples overlap (12-month returns every month), so there is no t-statistic here:
    read it as a description, and use the backtest's bootstrap for significance.
    """
    samples = []
    for s in stocks:
        if s.ticker not in total_return:
            continue
        px = total_return[s.ticker].dropna()
        fwd = px.shift(-horizon_days) / px - 1
        ends = pd.Series(px.index, index=px.index).groupby([px.index.year, px.index.month]).max().to_numpy()
        pct = s.table["pct"].reindex(px.index)
        frame = pd.DataFrame({"pct": pct.loc[ends], "fwd": fwd.loc[ends]}).dropna()
        if frame.empty:
            continue
        frame["excess"] = frame["fwd"] - frame["fwd"].mean()
        frame["zone"] = [zone(p, settings) for p in frame["pct"]]
        frame["ticker"] = s.ticker
        samples.append(frame)
    if not samples:
        return pd.DataFrame(columns=["samples", "stocks", "mean", "median", "vs_own_avg"])
    rows = pd.concat(samples)
    g = rows.groupby("zone")
    table = pd.DataFrame({
        "samples": g.size(),
        "stocks": g["ticker"].nunique(),
        "mean": g["fwd"].mean(),
        "median": g["fwd"].median(),
        "vs_own_avg": g["excess"].mean(),
    })
    return table.reindex([z for z in ("cheap", "neutral", "rich") if z in table.index])


def trade_stats(states: pd.DataFrame) -> dict:
    """Time in market, completed round trips and their average length, from hold_states."""
    in_days = states.to_numpy().sum()
    entries = (states & ~states.shift(1, fill_value=False)).to_numpy().sum()
    exits = (~states & states.shift(1, fill_value=False)).to_numpy().sum()
    return {
        "time_in_market": float(in_days / states.size) if states.size else np.nan,
        "entries": int(entries),
        "round_trips": int(exits),
        "avg_days_held": float(in_days / entries) if entries else np.nan,
    }
