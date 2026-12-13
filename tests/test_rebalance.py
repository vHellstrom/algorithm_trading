import pytest

from algo import __main__ as cli
from algo import rebalance
from algo.__main__ import build_strategy
from algo.engine import EngineConfig
from core.prices import fetch

from .conftest import make_prices
from .test_cli import random_walk_download


def build(spec):
    return build_strategy(spec, 0.001)


def test_spec_for_interval():
    assert rebalance.spec_for_interval({"type": "equal_weight", "rebalance_days": 21}, 63, False)["rebalance_days"] == 1
    assert rebalance.spec_for_interval({"type": "max_sharpe", "holding_days": 1}, 21, True)["holding_days"] == 21
    assert "holding_days" not in rebalance.spec_for_interval({"type": "risk_parity"}, 21, False)


def test_less_frequent_rebalancing_trades_less_and_costs_less():
    prices = make_prices(n_days=800, n_assets=5)
    cfg = EngineConfig(first_decision=60, band=0.0)
    table, rets = rebalance.compare_intervals(prices, {"type": "equal_weight"}, build, cfg, [1, 21, 252], [0.0])
    daily, monthly, yearly = (table.loc[f"{n}, band 0.0%"] for n in ("daily", "monthly", "yearly"))
    assert daily["trade_days_yr"] > monthly["trade_days_yr"] > yearly["trade_days_yr"]
    assert daily["costs_yr"] > monthly["costs_yr"] > yearly["costs_yr"]
    assert monthly["trade_days_yr"] == pytest.approx(252 / 21, rel=0.15)
    assert all(len(r) == len(prices) - 61 for r in rets.values())


def test_a_wider_band_trades_on_fewer_days():
    prices = make_prices(n_days=600, n_assets=5)
    cfg = EngineConfig(first_decision=60)
    table, _ = rebalance.compare_intervals(prices, {"type": "equal_weight"}, build, cfg, [1], [0.005, 0.05])
    assert table.loc["daily, band 0.5%", "trade_days_yr"] > table.loc["daily, band 5.0%", "trade_days_yr"]


def test_significance_marks_the_reference_row():
    prices = make_prices(n_days=600, n_assets=4)
    cfg = EngineConfig(first_decision=60)
    table, rets = rebalance.compare_intervals(prices, {"type": "risk_parity", "lookback": 60}, build, cfg, [1, 21], [0.01])
    out = rebalance.with_significance(table, rets, "daily, band 1.0%", n_boot=200)
    assert out.loc["daily, band 1.0%", "sharpe_vs_ref"] == 0.0
    assert out["p_value"].isna().sum() == 1
    assert "ref" in rebalance.format_table(out)


def test_rebalance_command_end_to_end(tmp_path, monkeypatch, isolated_data):
    monkeypatch.setattr(fetch, "_download_history", random_walk_download)
    config = tmp_path / "reb.yaml"
    config.write_text(
        "start: '2019-01-01'\nend: '2020-12-31'\nuniverse: [AAA, BBB, CCC, DDD]\n"
        "strategies:\n  - {type: risk_parity, lookback: 60}\n  - {type: max_sharpe, lookback: 60, max_weight: 0.5}\n"
        "rebalance_test: {intervals: [1, 21, 63], bands: [0.01, 0.03]}\n",
        encoding="utf-8",
    )
    report = cli.rebalance_config(config)
    for word in ("equal_weight (ref = daily, band 1.0%)", "risk_parity", "max_sharpe", "quarterly", "3.0%"):
        assert word in report
    assert report.rstrip().endswith("not financial advice.")
    print(report)
