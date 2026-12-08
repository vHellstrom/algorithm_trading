import sqlite3

import numpy as np
import pandas as pd

from algo import __main__ as cli
from core.prices import fetch


def random_walk_download(ticker, start, end):
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(sum(map(ord, ticker)))
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, len(idx)))
    hist = pd.DataFrame({"Close": close, "Adj Close": close, "Volume": 1.0, "Dividends": 0.0}, index=idx)
    return hist, {"longName": ticker, "exchange": "NMS", "currency": "USD", "quoteType": "EQUITY"}


def test_run_config_end_to_end(tmp_path, monkeypatch, isolated_data):
    monkeypatch.setattr(fetch, "_download_history", random_walk_download)
    config = tmp_path / "small.yaml"
    config.write_text(
        "start: '2019-01-01'\nend: '2020-12-31'\nuniverse: [AAA, BBB, CCC, DDD]\n"
        "strategies:\n  - {type: min_variance, lookback: 120, max_weight: 0.5}\n  - {type: max_sharpe, lookback: 120, max_weight: 0.5}\n"
        "benchmarks:\n  - {type: equal_weight}\n  - {type: buy_and_hold, ticker: SPY}\n",
        encoding="utf-8",
    )
    report = cli.run_config(config)
    assert "min_variance" in report and "max_sharpe" in report and "buy_and_hold_SPY" in report
    assert "Trading cost 10 bps" in report
    assert report.rstrip().endswith("not financial advice.")
    with sqlite3.connect(isolated_data / "algo" / "runs.db") as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 4
    print(report)
