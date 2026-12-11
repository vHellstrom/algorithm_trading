import json

import numpy as np
import pandas as pd
import pytest

from algo import __main__ as cli
from algo import fundamentals as fd
from algo import signals
from core.prices import fetch as price_fetch

from .test_cli import random_walk_download


def _fact(start, end, val, filed, form="10-K"):
    row = {"end": end, "val": val, "filed": filed, "form": form, "fy": int(end[:4]), "fp": "FY"}
    if start:
        row["start"] = start
    return row


def company(years=range(2012, 2025), roa=0.05, gp=0.3, equity_share=0.4, accrual=0.0, lag_days=45, bank=False):
    """Fake SEC company facts: fiscal year = calendar year, 10-K filed `lag_days` after year end."""
    tags = {k: [] for k in ["NetIncomeLoss", "GrossProfit", "Revenues", "CostOfRevenue", "Assets",
                            "StockholdersEquity", "Liabilities", "NetCashProvidedByUsedInOperatingActivities"]}
    for y in years:
        end, start = f"{y}-12-31", f"{y}-01-01"
        filed = (pd.Timestamp(end) + pd.Timedelta(days=lag_days)).date().isoformat()
        assets = 1000.0
        ni = roa * assets
        tags["Assets"].append(_fact(None, end, assets, filed))
        tags["StockholdersEquity"].append(_fact(None, end, equity_share * assets, filed))
        tags["Liabilities"].append(_fact(None, end, (1 - equity_share) * assets, filed))
        tags["NetIncomeLoss"].append(_fact(start, end, ni, filed))
        tags["NetCashProvidedByUsedInOperatingActivities"].append(_fact(start, end, ni - accrual * assets, filed))
        if not bank:
            tags["GrossProfit"].append(_fact(start, end, gp * assets, filed))
    return {"facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in tags.items() if v}}}


def test_first_filed_annual_value_wins_and_quarters_are_ignored():
    facts = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
        _fact("2019-01-01", "2019-12-31", 100, "2020-02-15"),
        _fact("2019-01-01", "2019-12-31", 90, "2021-02-15"),           # restated in the next 10-K
        _fact("2019-10-01", "2019-12-31", 30, "2020-02-15"),           # a quarter inside the 10-K
        _fact("2020-01-01", "2020-12-31", 120, "2020-11-01", "10-Q"),  # not a 10-K
    ]}}}}}
    out = fd._facts(facts, "NetIncomeLoss", flow=True)
    assert list(out["val"]) == [100]
    assert out["filed"].iloc[0] == pd.Timestamp("2020-02-15")


def test_annual_table_and_ratios_use_fallbacks():
    facts = company(years=[2019, 2020], bank=True)
    rev = [_fact("2020-01-01", "2020-12-31", 500.0, "2021-02-14")]
    cost = [_fact("2020-01-01", "2020-12-31", 200.0, "2021-02-14")]
    facts["facts"]["us-gaap"]["Revenues"] = {"units": {"USD": rev}}
    facts["facts"]["us-gaap"]["CostOfRevenue"] = {"units": {"USD": cost}}
    table = fd.annual_table(facts)
    assert list(table.index.year) == [2019, 2020]
    assert table.loc["2020-12-31", "filed"] == pd.Timestamp("2021-02-14")
    r = fd.ratios(table)
    assert np.isnan(r.loc["2019-12-31", "gross_profitability"])        # bank: no gross profit
    assert r.loc["2020-12-31", "gross_profitability"] == pytest.approx(0.3)
    assert r.loc["2020-12-31", "roe"] == pytest.approx(0.05 / 0.4)
    assert r.loc["2020-12-31", "low_leverage"] == pytest.approx(-0.6)
    negative = fd.ratios(fd.annual_table(company(years=[2020], equity_share=-0.1)))
    assert np.isnan(negative["roe"].iloc[0])


def test_point_in_time_waits_for_the_filing_and_drops_stale_figures():
    tables = {"A": fd.ratios(fd.annual_table(company(years=[2019, 2020], roa=0.05)))}
    tables["A"].loc["2020-12-31", "roa"] = 0.08
    dates = pd.DatetimeIndex(["2020-02-14", "2020-02-15", "2021-02-14", "2021-02-15", "2022-08-01"])
    roa = fd.point_in_time(tables, dates)["roa"]["A"]
    assert np.isnan(roa.iloc[0])                       # 2019 10-K filed 2020-02-14: usable the next day
    assert roa.iloc[1] == pytest.approx(0.05)
    assert roa.iloc[2] == pytest.approx(0.05)          # 2020 10-K filed 2021-02-14
    assert roa.iloc[3] == pytest.approx(0.08)
    assert np.isnan(roa.iloc[4])                       # fiscal 2020 is over 18 months old


def test_composite_needs_three_components_and_ranks_better_higher():
    idx = pd.DatetimeIndex(["2020-01-31"])
    good = {c: pd.DataFrame([[1.0, 0.0, 0.5]], index=idx, columns=list("abc")) for c in fd.COMPONENTS}
    for c in fd.COMPONENTS[2:]:
        good[c].loc[:, "c"] = np.nan                   # c has only two components
    q = fd.quality_scores(good)
    assert q.loc[idx[0], "a"] > q.loc[idx[0], "b"] and np.isnan(q.loc[idx[0], "c"])


def test_planted_quality_premium_is_found():
    rng = np.random.default_rng(0)
    n, days = 20, pd.bdate_range("2013-01-01", "2024-12-31")
    roas = np.linspace(-0.02, 0.12, n)
    tables = {f"S{i}": fd.ratios(fd.annual_table(company(roa=r, gp=0.1 + r, accrual=-r / 2, equity_share=0.3 + r)))
              for i, r in enumerate(roas)}
    drift = 0.0002 + 0.01 * (roas - roas.mean())
    rets = drift + rng.normal(0, 0.01, (len(days), n))
    prices = pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=days, columns=list(tables))
    frames = fd.point_in_time(tables, signals.month_ends(days))
    stats = signals.summarise(signals.monthly_stats(signals.scores_panel(prices, fd.quality_scores(frames))))
    assert stats["mean_ic"] > 0.1 and stats["ic_t"] > 3


def test_fetch_needs_a_user_agent(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(SystemExit):
        fd.fetch(["AAPL"])


def test_fetch_saves_files_and_reports_missing_ciks(monkeypatch, isolated_data):
    calls = []

    def fake_get(url, ua):
        calls.append((url, ua))
        if url.endswith("company_tickers.json"):
            return {"0": {"ticker": "AAA", "cik_str": 1}, "1": {"ticker": "BRK.B", "cik_str": 2}}
        return company(years=[2020])

    monkeypatch.setattr(fd, "_get", fake_get)
    status = fd.fetch(["AAA", "BRK-B", "ZZZ", "OLD"], ciks={"OLD": 99}, user_agent="Test test@example.com",
                      progress=lambda m: None, pause=0)
    assert status["AAA"] == "ok" and status["BRK-B"] == "ok" and status["OLD"] == "ok"
    assert status["ZZZ"].startswith("no CIK")
    assert any("CIK0000000099" in u for u, _ in calls)
    assert set(fd.load(["AAA", "BRK-B", "ZZZ"])) == {"AAA", "BRK-B"}
    assert all(ua == "Test test@example.com" for _, ua in calls)


def test_signal_command_adds_quality_when_figures_exist(tmp_path, monkeypatch, isolated_data):
    monkeypatch.setattr(price_fetch, "_download_history", random_walk_download)
    tickers = [f"T{i:02d}" for i in range(12)]
    out = fd.fundamentals_dir()
    out.mkdir(parents=True)
    for i, t in enumerate(tickers):
        (out / f"{t}.json").write_text(json.dumps(company(roa=0.01 * i)), encoding="utf-8")
    config = tmp_path / "sig.yaml"
    config.write_text(f"start: '2016-01-01'\nend: '2020-12-31'\nuniverse: [{', '.join(tickers)}]\n"
                      "tuning: {first_test_year: 2019, grids: {}}\n", encoding="utf-8")
    report = cli.signal_config(config)
    for word in ("quality (composite)", "gross_profitability", "low_leverage", "12 of 12 stocks", "By year, quality (composite)"):
        assert word in report
    assert report.rstrip().endswith("not financial advice.")
