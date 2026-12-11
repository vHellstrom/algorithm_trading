"""
Does a return signal predict anything? Monthly cross-sectional tests of momentum,
independent of any optimizer.

At each month end t, every stock gets a score from prices up to t (k-1 momentum:
the return from k trading days ago to `skip` days ago). It is compared with the
stock's return over the next month:

- IC: Spearman rank correlation between score and next-month return, one per month.
  Mean IC is the usual measure of signal strength; 0.02 to 0.05 is typical for a
  signal worth using in a broad universe, 0 is nothing.
- Hit rate: share of months with a positive IC.
- Top-minus-bottom: average next-month return of the top third by score minus the
  bottom third, annualised (x 12). What a simple long-short on the signal earned,
  before costs.

t-statistics treat months as independent. The scores overlap from month to month
but the forward returns don't, so this is close to right; with ~100 months a mean
IC needs about |t| > 2 to mean anything.

Prices are in the panel's base currency, so for a Nordic and US universe in SEK the
currency move is part of both the score and the outcome, as it is for the portfolio.
A stock that exits during a month counts with its return up to its last price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_STOCKS = 10


def month_ends(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month in the index."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().to_numpy())


def momentum_scores(prices: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Return from `lookback` trading days ago to `skip` days ago, for every day (NaN where either price is missing)."""
    return prices.shift(skip) / prices.shift(lookback) - 1


def monthly_panel(prices: pd.DataFrame, lookback: int, skip: int) -> pd.DataFrame:
    """Long table: one row per (month end, stock) with its momentum score and next-month return."""
    ends = month_ends(prices.index)
    return scores_panel(prices, momentum_scores(prices, lookback, skip).loc[ends])


def scores_panel(prices: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """
    The same long table for any score known at month ends (rows: the month ends of
    `prices`, columns: tickers). The caller makes sure a score at t uses nothing after t.
    """
    ends = month_ends(prices.index)
    scores = scores.reindex(index=ends, columns=prices.columns)
    held = prices.ffill()  # an exit keeps its last price, so its final month counts
    start = prices.loc[ends]
    nxt = held.loc[ends].shift(-1)
    fwd = (nxt / start - 1).where(start.notna())
    rows = pd.DataFrame({"score": scores.stack(future_stack=True), "fwd": fwd.stack(future_stack=True)}).dropna()
    rows.index.names = ["date", "ticker"]
    return rows


def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 and x.std() > 0 else np.nan


def monthly_stats(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per month: IC, top-minus-bottom-third return, number of stocks."""
    out = {}
    for date, g in rows.groupby(level="date"):
        if len(g) < MIN_STOCKS or g["score"].nunique() < 2:
            continue  # too few stocks, or a score that doesn't tell them apart
        ranks = g["score"].rank()
        ic = ranks.corr(g["fwd"].rank())
        third = len(g) // 3
        order = g.sort_values("score")
        spread = order["fwd"].iloc[-third:].mean() - order["fwd"].iloc[:third].mean()
        out[date] = {"ic": ic, "spread": spread, "stocks": len(g)}
    if not out:
        return pd.DataFrame(columns=["ic", "spread", "stocks"], index=pd.DatetimeIndex([]), dtype=float)
    return pd.DataFrame(out).T


def summarise(monthly: pd.DataFrame) -> dict:
    if monthly.empty:
        return {"months": 0, "mean_ic": np.nan, "ic_t": np.nan, "hit_rate": np.nan, "spread_yr": np.nan, "spread_t": np.nan}
    return {
        "months": len(monthly),
        "mean_ic": float(monthly["ic"].mean()),
        "ic_t": _t(monthly["ic"]),
        "hit_rate": float((monthly["ic"] > 0).mean()),
        "spread_yr": float(monthly["spread"].mean() * 12),
        "spread_t": _t(monthly["spread"]),
    }


def by_year(monthly: pd.DataFrame) -> pd.DataFrame:
    g = monthly.groupby(monthly.index.year)
    return pd.DataFrame({
        "months": g.size(),
        "mean_ic": g["ic"].mean(),
        "hit_rate": g["ic"].apply(lambda x: (x > 0).mean()),
        "spread_yr": g["spread"].mean() * 12,
    })


def format_report(results: dict[str, pd.DataFrame], split_year: int | None) -> str:
    """`results` maps a signal label to its monthly_stats table."""
    def fmt(d: dict) -> list[str]:
        if not d["months"]:
            return ["0", "n/a", "n/a", "n/a", "n/a", "n/a"]
        return [str(d["months"]), f"{d['mean_ic']:+.3f}", f"{d['ic_t']:+.1f}", f"{d['hit_rate']:.0%}",
                f"{d['spread_yr']:+.1%}", f"{d['spread_t']:+.1f}"]

    header = ["signal", "period", "months", "mean IC", "IC t", "IC > 0", "top-bottom /yr", "spread t"]
    rows = []
    for label, monthly in results.items():
        rows.append([label, "all", *fmt(summarise(monthly))])
        if split_year is not None:
            rows.append([label, f"< {split_year}", *fmt(summarise(monthly[monthly.index.year < split_year]))])
            rows.append([label, f">= {split_year}", *fmt(summarise(monthly[monthly.index.year >= split_year]))])
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "  ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True)))
    return "\n".join([line(header)] + [line(r) for r in rows])
