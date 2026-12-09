import sqlite3

import numpy as np
import pandas as pd

from algo import __main__ as cli
from core.prices import fetch


def random_walk_download(ticker, start, end):
    idx = pd.bdate_range(start, min(pd.Timestamp(end), pd.Timestamp("2020-06-30")) if ticker == "EEE" else end)
    rng = np.random.default_rng(sum(map(ord, ticker)))
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, len(idx)))
    hist = pd.DataFrame({"Close": close, "Adj Close": close, "Volume": 1.0, "Dividends": 0.0}, index=idx)
    return hist, {"longName": ticker, "exchange": "NMS", "currency": "USD", "quoteType": "EQUITY"}


def test_run_config_end_to_end(tmp_path, monkeypatch, isolated_data):
    monkeypatch.setattr(fetch, "_download_history", random_walk_download)
    config = tmp_path / "small.yaml"
    config.write_text(
        "start: '2019-01-01'\nend: '2020-12-31'\nuniverse: [AAA, BBB, CCC, DDD, EEE]\n"
        "strategies:\n  - {type: min_variance, lookback: 120, max_weight: 0.5}\n  - {type: max_sharpe, lookback: 120, max_weight: 0.5}\n"
        "benchmarks:\n  - {type: equal_weight}\n  - {type: buy_and_hold, ticker: SPY}\n",
        encoding="utf-8",
    )
    report = cli.run_config(config)
    assert "min_variance" in report and "max_sharpe" in report and "buy_and_hold_SPY" in report
    assert "Trading cost 10 bps" in report
    assert "EEE after 2020-06-30" in report
    assert "Sharpe gap vs equal_weight" in report
    assert report.rstrip().endswith("not financial advice.")
    with sqlite3.connect(isolated_data / "algo" / "runs.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 4
    print(report)


def test_shipped_configs_parse():
    import yaml

    from core.paths import REPO_ROOT

    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert len(cfg["universe"]) == len(set(cfg["universe"])), path.name
        for spec in cfg.get("strategies") or [cfg["strategy"]]:
            s = cli.build_strategy(spec, trading_cost=0.001)
            assert getattr(s, "max_weight", 1.0) * len(cfg["universe"]) >= 1, path.name
    top30 = yaml.safe_load((REPO_ROOT / "configs" / "top30_2014.yaml").read_text(encoding="utf-8"))
    assert len(top30["universe"]) == 30
