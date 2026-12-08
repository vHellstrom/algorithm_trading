import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def isolated_data(tmp_path, monkeypatch):
    """No test ever touches a real price store or run store."""
    monkeypatch.setenv("FINANCE_HUB_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


def make_prices(n_days=400, n_assets=4, vols=None, seed=0, start="2020-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vols = vols or [0.01 * (i + 1) for i in range(n_assets)]
    rets = rng.normal(0.0003, vols, size=(n_days, n_assets))
    idx = pd.bdate_range(start, periods=n_days)
    return pd.DataFrame(100 * np.cumprod(1 + rets, axis=0), index=idx, columns=[f"A{i}" for i in range(n_assets)])
