import numpy as np
import pandas as pd

from algo import significance as sig


def _series(values, start="2015-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


def test_indices_shape_range_and_mean_block_length():
    idx = sig.stationary_indices(1000, 200, 20.0, np.random.default_rng(1))
    assert idx.shape == (200, 1000) and idx.min() >= 0 and idx.max() < 1000
    continues = (idx[:, 1:] == (idx[:, :-1] + 1) % 1000).mean()
    assert abs(1 / (1 - continues) - 20) < 2  # mean block length close to 20 days


def test_identical_series_have_no_gap():
    r = _series(np.random.default_rng(0).normal(0.0005, 0.01, 1500))
    out = sig.sharpe_diff_test(r, r, n_boot=300)
    assert out["diff"] == 0 and out["p_value"] == 1.0
    assert out["ci_low"] == 0 and out["ci_high"] == 0


def test_clear_edge_is_detected():
    rng = np.random.default_rng(2)
    market = rng.normal(0.0003, 0.01, 2000)
    bench = _series(market)
    strat = _series(market + rng.normal(0.0008, 0.002, 2000))  # same market plus a steady extra return
    out = sig.sharpe_diff_test(strat, bench, n_boot=500)
    assert out["diff"] > 0.5 and out["p_value"] < 0.01 and out["ci_low"] > 0


def test_same_distribution_is_not_flagged():
    rng = np.random.default_rng(3)
    market = rng.normal(0.0004, 0.01, 2000)
    a = _series(market + rng.normal(0, 0.003, 2000))
    b = _series(market + rng.normal(0, 0.003, 2000))
    out = sig.sharpe_diff_test(a, b, n_boot=500)
    assert out["p_value"] > 0.05 and out["ci_low"] < 0 < out["ci_high"]


def test_only_common_days_are_used_and_short_series_give_nan():
    a = _series(np.random.default_rng(4).normal(0, 0.01, 300))
    b = _series(np.random.default_rng(5).normal(0, 0.01, 300), start="2015-06-01")
    assert sig.sharpe_diff_test(a, b, n_boot=100)["days"] == len(a.index.intersection(b.index))
    short = sig.sharpe_diff_test(a.iloc[:20], a.iloc[:20])
    assert short["days"] == 20 and np.isnan(short["p_value"])


def test_table_and_benchmark_choice():
    rng = np.random.default_rng(6)
    cols = {name: _series(rng.normal(0.0004, 0.01, 800)) for name in ("x", "equal_weight", "y")}
    assert sig.pick_benchmark(cols) == "equal_weight"
    assert sig.pick_benchmark(cols, "y") == "y"
    assert sig.pick_benchmark({"x": 1}) is None
    table = sig.sharpe_table(cols, "equal_weight", n_boot=100)
    assert list(table.index) == ["x", "y"]
    text = sig.format_sharpe_table(table, "equal_weight", 21, 100)
    assert "Sharpe gap vs equal_weight" in text and "no clear difference" in text
