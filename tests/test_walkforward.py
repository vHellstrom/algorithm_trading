import numpy as np
import pandas as pd
import pytest

from algo import __main__ as cli
from algo import walkforward as wf
from algo.engine import EngineConfig, RunResult
from core.prices import fetch


def fake_run(returns: pd.Series, weights: dict) -> RunResult:
    equity = 100.0 * (1 + returns).cumprod()
    w = pd.DataFrame({k: v for k, v in weights.items()}, index=returns.index)
    return RunResult("x", equity, w, pd.DataFrame(), pd.Series(0.0, index=returns.index), EngineConfig())


IDX = pd.bdate_range("2016-01-01", "2019-12-31")


def noisy(mean_by_year: dict, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    mu = np.array([mean_by_year[d.year] for d in IDX])
    return pd.Series(mu + rng.normal(0, 0.01, len(IDX)), index=IDX)


def test_expand_grid_and_folds():
    assert len(wf.expand_grid({"a": [1, 2], "b": [3, 4, 5]})) == 6
    folds = wf.make_folds(IDX, IDX[10], first_test_year=2018)
    assert [f.test_year for f in folds] == [2018, 2019]
    assert folds[0].train == (IDX[10], IDX[IDX.year == 2017][-1])
    assert folds[1].train[1] == IDX[IDX.year == 2018][-1]
    assert folds[1].test[0] == IDX[IDX.year == 2019][0]


def test_choice_uses_only_the_past_and_hindsight_differs():
    # A is good until 2017 and bad after; B the reverse.
    a = noisy({2016: 0.002, 2017: 0.002, 2018: -0.002, 2019: -0.002}, 1)
    b = noisy({2016: -0.002, 2017: -0.002, 2018: 0.002, 2019: 0.002}, 2)
    runs = {(("p", "A"),): fake_run(a, {"x": 1.0, "y": 0.0}), (("p", "B"),): fake_run(b, {"x": 0.0, "y": 1.0})}
    folds = wf.make_folds(IDX, IDX[0], 2018)
    res = wf.walk_forward("s", runs, folds, cost_bps=10)
    # 2018 is chosen on 2016-2017 only, so it must be A even though B wins in 2018.
    assert res.choices[0] == (("p", "A"),)
    best, _ = wf.hindsight_best(res)
    assert best == (("p", "B"),)


def test_switching_parameters_pays_the_move_between_holdings():
    # A wins on 2016-2017, so it trades 2018. B is so strong in 2018 that it wins on 2016-2018 and trades 2019.
    a = noisy({2016: 0.002, 2017: 0.002, 2018: -0.001, 2019: 0.0}, 3)
    b = noisy({2016: 0.0, 2017: 0.0, 2018: 0.006, 2019: 0.0}, 4)
    runs = {(("p", "A"),): fake_run(a, {"x": 1.0, "y": 0.0}), (("p", "B"),): fake_run(b, {"x": 0.0, "y": 1.0})}
    folds = wf.make_folds(IDX, IDX[0], 2018)
    res = wf.walk_forward("s", runs, folds, cost_bps=10)
    assert res.choices == [(("p", "A"),), (("p", "B"),)]
    day = folds[1].test[0]
    raw = wf.net_returns(runs[(("p", "B"),)]).loc[day]
    # Moving 100 % from x to y trades 2 units of weight at 10 bps.
    assert res.returns.loc[day] == pytest.approx(raw - 2 * 0.001)
    assert res.returns.loc[folds[0].test[0]] == pytest.approx(wf.net_returns(runs[(("p", "A"),)]).loc[folds[0].test[0]])


def random_walk_download(ticker, start, end):
    idx = pd.bdate_range(start, end)
    rng = np.random.default_rng(sum(map(ord, ticker)))
    close = 100 * np.cumprod(1 + rng.normal(0.0004, 0.012, len(idx)))
    hist = pd.DataFrame({"Close": close, "Adj Close": close, "Volume": 1.0, "Dividends": 0.0}, index=idx)
    return hist, {"longName": ticker, "exchange": "NMS", "currency": "USD", "quoteType": "EQUITY"}


def test_tune_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "_download_history", random_walk_download)
    config = tmp_path / "t.yaml"
    config.write_text(
        "start: '2017-01-02'\nend: '2020-12-31'\nuniverse: [AAA, BBB, CCC, DDD]\n"
        "strategies:\n  - {type: min_variance, lookback: 60, max_weight: 0.5}\n  - {type: risk_parity, lookback: 60}\n"
        "benchmarks:\n  - {type: equal_weight}\n  - {type: buy_and_hold, ticker: SPY}\n"
        "tuning:\n  first_test_year: 2019\n  grids:\n"
        "    min_variance: {lookback: [40, 80], holding_days: [21, 252]}\n"
        "    risk_parity: {lookback: [40, 80]}\n",
        encoding="utf-8",
    )
    report = cli.tune_config(config)
    for word in ("min_variance_wf", "min_variance_best", "min_variance_cfg", "risk_parity_wf", "risk_parity_cfg", "buy_and_hold_SPY"):
        assert word in report
    assert "2019" in report and "2020" in report
    tested = report.split("Sharpe gap")[1]
    assert "min_variance_wf" in tested and "buy_and_hold_SPY" in tested
    assert "_best" not in tested.split("p_value =")[0] and "_cfg" not in tested.split("p_value =")[0]
    assert report.rstrip().endswith("not financial advice.")
