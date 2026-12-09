"""
Is a Sharpe ratio gap real or noise? A paired stationary block bootstrap
(Politis & Romano 1994) of the Sharpe difference between a strategy and a
benchmark, in the spirit of Ledoit & Wolf (2008).

Why this design:
- Paired: both return series are resampled on the same days, so their strong
  correlation (same stocks, same market) is kept. Testing each Sharpe on its own
  would hugely overstate the uncertainty of the *difference*.
- Blocks with random length (mean `block_days`) keep volatility clustering and
  short autocorrelation, which an i.i.d. bootstrap would destroy.
- The p-value uses the bootstrap distribution centred on the observed gap
  (the "no difference" world), two-sided.

Limits: one test per strategy, no correction for running several (with 6 tests
at 5 %, about a 26 % chance that at least one looks significant by luck), and a
`_best` (hindsight) column is chosen on the same years it is tested on, so its
p-value is too optimistic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _sharpe(r: np.ndarray, axis: int = -1) -> np.ndarray:
    sd = r.std(axis=axis, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sd > 0, r.mean(axis=axis) / sd * np.sqrt(TRADING_DAYS), np.nan)


def stationary_indices(n: int, n_boot: int, block_days: float, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n) day indices: blocks start at random days, lengths are geometric with mean `block_days`, wrapping round."""
    p = 1.0 / block_days
    starts = rng.integers(0, n, size=(n_boot, n))
    new_block = rng.random((n_boot, n)) < p
    new_block[:, 0] = True
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def sharpe_diff_test(strategy: pd.Series, benchmark: pd.Series, n_boot: int = 2000,
                     block_days: float = 21.0, seed: int = 0) -> dict:
    """Annualised Sharpe gap (strategy minus benchmark) on their common days, 95 % interval and two-sided p-value."""
    both = pd.concat([strategy, benchmark], axis=1, join="inner").dropna()
    a, b = both.iloc[:, 0].to_numpy(), both.iloc[:, 1].to_numpy()
    n = len(a)
    if n < 2 * block_days:
        return {"sharpe": np.nan, "bench_sharpe": np.nan, "diff": np.nan, "ci_low": np.nan,
                "ci_high": np.nan, "p_value": np.nan, "days": n}
    diff = float(_sharpe(a) - _sharpe(b))
    idx = stationary_indices(n, n_boot, block_days, np.random.default_rng(seed))
    boot = _sharpe(a[idx], axis=1) - _sharpe(b[idx], axis=1)
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = float((np.abs(boot - diff) >= abs(diff)).mean()) if np.isfinite(diff) else np.nan
    return {"sharpe": float(_sharpe(a)), "bench_sharpe": float(_sharpe(b)), "diff": diff,
            "ci_low": float(lo), "ci_high": float(hi), "p_value": p, "days": n}


def sharpe_table(columns: dict[str, pd.Series], benchmark: str, **kwargs) -> pd.DataFrame:
    """One row per column other than `benchmark`."""
    bench = columns[benchmark]
    rows = {name: sharpe_diff_test(r, bench, **kwargs) for name, r in columns.items() if name != benchmark}
    return pd.DataFrame(rows).T


def format_sharpe_table(table: pd.DataFrame, benchmark: str, block_days: float, n_boot: int) -> str:
    def verdict(row):
        if not np.isfinite(row.p_value):
            return "too few days"
        if row.p_value < 0.05:
            return "better" if row["diff"] > 0 else "worse"
        return "no clear difference"

    out = pd.DataFrame({
        "sharpe": table["sharpe"].map("{:.2f}".format),
        f"vs {benchmark}": table["diff"].map("{:+.2f}".format),
        "95% interval": [f"{lo:+.2f} to {hi:+.2f}" for lo, hi in zip(table["ci_low"], table["ci_high"], strict=True)],
        "p_value": table["p_value"].map("{:.2f}".format),
        "verdict (5% level)": [verdict(r) for _, r in table.iterrows()],
    })
    return "\n".join([
        f"Sharpe gap vs {benchmark} (paired block bootstrap, {n_boot} resamples, blocks of ~{block_days:g} days):",
        out.to_string(),
        ("p_value = chance of a gap this large if the true Sharpe ratios were equal. Several tests at once: expect"
         " one false 'better' or 'worse' in about 20 tests; _best columns are picked with hindsight, so read them as optimistic."),
    ])


def pick_benchmark(names, preferred: str | None = None) -> str | None:
    names = list(names)
    for candidate in (preferred, "equal_weight"):
        if candidate and candidate in names:
            return candidate
    return None
