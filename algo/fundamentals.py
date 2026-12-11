"""
Point-in-time annual fundamentals for US stocks from SEC filings (XBRL "company facts").

Why SEC: free, the full 10-K history since about 2009, and every figure carries the
date it was filed. A score built on day t uses only 10-Ks filed before t, so the
test can't see a figure before the market could. Where a later 10-K restates an
earlier year, the first-filed value is kept: that is what was known at the time.

Fetching (laptop): SEC asks automated clients to identify themselves. Set
SEC_USER_AGENT to "your name your@email" before `python -m algo fundamentals`.
Files go to data/algo/fundamentals/<TICKER>.json (never committed).

Quality components, each ranked across stocks every month (higher rank = better):
- gross profitability: gross profit / assets (Novy-Marx 2013); missing for banks
- ROA: net income / assets
- ROE: net income / equity (missing when equity <= 0)
- low accruals: -(net income - operating cash flow) / assets (Sloan 1996)
- low leverage: -liabilities / assets
The composite is the average of the ranks a stock has (at least 3 of 5).
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from core.paths import data_root

TAGS = {
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "gross_profit": ["GrossProfit"],
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "assets": ["Assets"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "liabilities": ["Liabilities"],
    "liabilities_and_equity": ["LiabilitiesAndStockholdersEquity"],
}
FLOWS = {"net_income", "gross_profit", "revenue", "cost_of_revenue", "ocf"}
COMPONENTS = ["gross_profitability", "roa", "roe", "low_accruals", "low_leverage"]
MIN_COMPONENTS = 3


def fundamentals_dir() -> Path:
    return data_root() / "algo" / "fundamentals"


# --- fetching -------------------------------------------------------------

def _get(url: str, user_agent: str) -> dict:
    import requests

    resp = requests.get(url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"}, timeout=60)
    resp.raise_for_status()
    return resp.json()


def cik_map(user_agent: str) -> dict[str, int]:
    """Ticker -> CIK from SEC's current list. Class shares use a dash (BRK-B)."""
    raw = _get("https://www.sec.gov/files/company_tickers.json", user_agent)
    return {row["ticker"].upper().replace(".", "-"): int(row["cik_str"]) for row in raw.values()}


def fetch(tickers: list[str], ciks: dict[str, int] | None = None, user_agent: str | None = None,
          progress=print, pause: float = 0.2) -> dict[str, str]:
    """Download company facts for each ticker; returns ticker -> 'ok' or the reason it failed."""
    user_agent = user_agent or os.environ.get("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise SystemExit('Set SEC_USER_AGENT to "your name your@email" first (SEC requires it for automated access).')
    known = {**cik_map(user_agent), **{k.upper(): int(v) for k, v in (ciks or {}).items()}}
    out_dir = fundamentals_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    status = {}
    for ticker in tickers:
        cik = known.get(ticker.upper())
        if cik is None:
            status[ticker] = "no CIK (add it under fundamentals.cik in the config)"
        else:
            try:
                facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json", user_agent)
                (out_dir / f"{ticker}.json").write_text(json.dumps(facts), encoding="utf-8")
                status[ticker] = "ok"
            except (OSError, ValueError) as exc:  # requests errors are OSErrors; bad JSON is a ValueError
                status[ticker] = f"failed: {exc}"
            time.sleep(pause)  # SEC allows 10 requests a second
        progress(f"  {ticker}: {status[ticker]}")
    return status


def load(tickers: list[str]) -> dict[str, dict]:
    out = {}
    for t in tickers:
        path = fundamentals_dir() / f"{t}.json"
        if path.exists():
            out[t] = json.loads(path.read_text(encoding="utf-8"))
    return out


# --- parsing --------------------------------------------------------------

def _facts(companyfacts: dict, tag: str, flow: bool) -> pd.DataFrame:
    """First-filed annual 10-K values of one us-gaap tag, one row per fiscal-year end."""
    units = companyfacts.get("facts", {}).get("us-gaap", {}).get(tag, {}).get("units", {})
    rows = units.get("USD", [])
    df = pd.DataFrame(rows)
    if df.empty or "form" not in df:
        return pd.DataFrame(columns=["end", "filed", "val"])
    df = df[df["form"].isin(["10-K", "10-K405", "10-KT"])].copy()
    df["end"] = pd.to_datetime(df["end"])
    df["filed"] = pd.to_datetime(df["filed"])
    if flow:
        if "start" not in df:
            return pd.DataFrame(columns=["end", "filed", "val"])
        days = (df["end"] - pd.to_datetime(df["start"])).dt.days
        df = df[(days >= 340) & (days <= 380)]
    return df.sort_values("filed").drop_duplicates("end", keep="first")[["end", "filed", "val"]]


def annual_table(companyfacts: dict) -> pd.DataFrame:
    """
    One row per fiscal-year end with the fields above and `filed`, the date the
    first 10-K reporting that year's figures was filed. For each field the first
    tag in TAGS that has a value for that year wins.
    """
    pieces = {}
    filed = {}
    for field, tags in TAGS.items():
        series = None
        for tag in tags:
            f = _facts(companyfacts, tag, field in FLOWS)
            if f.empty:
                continue
            s = f.set_index("end")["val"]
            fd = f.set_index("end")["filed"]
            series = s if series is None else series.combine_first(s)
            for end, d in fd.items():
                filed[end] = min(filed.get(end, d), d)
        if series is not None:
            pieces[field] = series
    if not pieces or "assets" not in pieces:
        return pd.DataFrame()
    table = pd.DataFrame(pieces)
    # Keep fiscal years that have a balance sheet; the filing date is the first 10-K with that year end.
    table = table[table["assets"].notna()]
    table["filed"] = [filed[e] for e in table.index]
    return table.sort_index()


def ratios(table: pd.DataFrame) -> pd.DataFrame:
    """The five quality components per fiscal year (NaN where an input is missing)."""
    t = table.reindex(columns=list(TAGS) + ["filed"])
    assets = t["assets"].where(t["assets"] > 0)
    gross = t["gross_profit"].fillna(t["revenue"] - t["cost_of_revenue"])
    liabilities = t["liabilities"].fillna(t["liabilities_and_equity"] - t["equity"])
    out = pd.DataFrame({
        "gross_profitability": gross / assets,
        "roa": t["net_income"] / assets,
        "roe": t["net_income"] / t["equity"].where(t["equity"] > 0),
        "low_accruals": -(t["net_income"] - t["ocf"]) / assets,
        "low_leverage": -liabilities / assets,
        "filed": t["filed"],
    }, index=t.index)
    return out


def point_in_time(ratio_tables: dict[str, pd.DataFrame], dates: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """
    For each component, a dates x tickers frame of the latest fiscal year filed
    strictly before each date (filed on day d -> usable from day d + 1), and only
    if that fiscal year ended within the last 18 months (stale figures are dropped).
    """
    frames = {c: pd.DataFrame(index=dates, columns=list(ratio_tables), dtype=float) for c in COMPONENTS}
    for ticker, r in ratio_tables.items():
        if r.empty:
            continue
        r = r.reset_index(names="end").sort_values(["filed", "end"])
        pos = np.searchsorted(r["filed"].to_numpy(), dates.to_numpy(), side="left") - 1
        for i, d in enumerate(dates):
            if pos[i] < 0:
                continue
            row = r.iloc[pos[i]]
            if (d - row["end"]).days > 548:
                continue
            for c in COMPONENTS:
                frames[c].at[d, ticker] = row[c]
    return frames


def quality_scores(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average cross-sectional rank (0 to 1) over the components a stock has; NaN with fewer than MIN_COMPONENTS."""
    ranks = [f.rank(axis=1, pct=True) for f in frames.values()]
    stacked = np.stack([r.to_numpy(dtype=float) for r in ranks])
    count = np.sum(~np.isnan(stacked), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN cells: "mean of empty slice"
        mean = np.nanmean(stacked, axis=0)
    mean[count < MIN_COMPONENTS] = np.nan
    first = next(iter(frames.values()))
    return pd.DataFrame(mean, index=first.index, columns=first.columns)
