import numpy as np
import pandas as pd
import pytest

from algo.optimize import ledoit_wolf_cov, min_variance


def test_two_asset_matches_closed_form():
    s1, s2, rho = 0.20, 0.30, 0.3
    s12 = rho * s1 * s2
    cov = pd.DataFrame([[s1**2, s12], [s12, s2**2]], index=["a", "b"], columns=["a", "b"])
    expected_a = (s2**2 - s12) / (s1**2 + s2**2 - 2 * s12)
    w = min_variance(cov)
    assert w["a"] == pytest.approx(expected_a, abs=1e-5)
    assert w.sum() == pytest.approx(1.0)


def test_cap_binds():
    cov = pd.DataFrame(np.diag([0.01, 0.09, 0.16, 0.25]), index=list("abcd"), columns=list("abcd"))
    w = min_variance(cov, max_weight=0.3)
    assert w.max() <= 0.3 + 1e-6
    assert w.min() >= -1e-9
    assert w.sum() == pytest.approx(1.0)


def test_infeasible_cap_is_refused():
    cov = pd.DataFrame(np.eye(3), index=list("abc"), columns=list("abc"))
    with pytest.raises(ValueError):
        min_variance(cov, max_weight=0.3)


def test_turnover_penalty_keeps_previous_weights():
    cov = pd.DataFrame(np.diag([0.04, 0.0401]), index=["a", "b"], columns=["a", "b"])
    prev = pd.Series({"a": 0.7, "b": 0.3})
    free = min_variance(cov)
    sticky = min_variance(cov, prev=prev, turnover_penalty=1.0)
    assert free["a"] == pytest.approx(0.5, abs=0.01)
    assert sticky["a"] == pytest.approx(0.7, abs=1e-4)


def test_ledoit_wolf_is_annualised_and_symmetric():
    rng = np.random.default_rng(1)
    rets = pd.DataFrame(rng.normal(0, 0.01, size=(500, 3)), columns=list("xyz"))
    cov = ledoit_wolf_cov(rets)
    assert np.allclose(cov, cov.T)
    assert np.diag(cov) == pytest.approx([0.0252] * 3, rel=0.15)
