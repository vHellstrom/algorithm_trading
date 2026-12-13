"""
How often to rebalance? The same strategy run with decisions every N trading days
and with different no-trade bands, on the same prices and costs.

Two levers, both in the engine:
- `decide_every`: calendar rebalancing. The strategy is asked for targets only every
  N trading days (1 daily, 5 weekly, 21 monthly, 63 quarterly, 252 yearly).
- `band`: threshold rebalancing. On a decision day the portfolio is traded only if
  some weight is more than `band` (absolute weight) from its target.

For strategies with a turnover penalty, `holding_days` is set to the interval, so
the penalty amortises the cost over the time a decision actually stands. Each row
is compared with the strategy's daily run at the config's band by the paired
bootstrap of the Sharpe gap (algo.significance).
"""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from algo import metrics, significance
from algo.engine import EngineConfig, RunResult, run

DEFAULT_INTERVALS = [1, 5, 21, 63, 126, 252]
INTERVAL_NAMES = {1: "daily", 5: "weekly", 21: "monthly", 63: "quarterly", 126: "half-yearly", 252: "yearly"}


def interval_name(days: int) -> str:
    return INTERVAL_NAMES.get(days, f"every {days} days")


def spec_for_interval(spec: dict, interval: int, has_holding_days: bool) -> dict:
    """1/N trades on every decision; penalised optimizers amortise costs over the interval."""
    spec = dict(spec)
    if spec["type"] == "equal_weight":
        spec["rebalance_days"] = 1
    elif has_holding_days:
        spec["holding_days"] = interval
    return spec


def cost_per_year(result: RunResult) -> float:
    eq = metrics.invested_period(result)
    years = len(eq) / metrics.TRADING_DAYS
    return float(result.costs.loc[eq.index].sum() / eq.mean() / years) if years > 0 else float("nan")


def compare_intervals(prices: pd.DataFrame, spec: dict, build, engine_cfg: EngineConfig,
                      intervals: list[int], bands: list[float], progress=None) -> tuple[pd.DataFrame, dict]:
    """
    Runs `spec` for every interval x band. Returns a table (one row per run) and the
    net daily returns per row label, measured from the common first decision.
    """
    rows, rets = [], {}
    probe = build(spec)
    has_holding = "holding_days" in getattr(type(probe), "__dataclass_fields__", {})
    for band in bands:
        for interval in intervals:
            cfg = replace(engine_cfg, decide_every=interval, band=band)
            strategy = build(spec_for_interval(spec, interval, has_holding))
            if progress:
                progress(f"  {spec['type']}: {interval_name(interval)}, band {band:.1%}")
            result = run(prices, strategy, cfg)
            s = metrics.summarise(result)
            label = f"{interval_name(interval)}, band {band:.1%}"
            rows.append({
                "rebalance": interval_name(interval), "band": band, "cagr": s["cagr"], "volatility": s["volatility"],
                "sharpe": s["sharpe"], "max_drawdown": s["max_drawdown"], "turnover": s["turnover_per_year"],
                "costs_yr": cost_per_year(result),
                "trade_days_yr": s["trading_days_with_trades"] / (len(metrics.invested_period(result)) / metrics.TRADING_DAYS),
                "label": label,
            })
            first = engine_cfg.first_decision or 0
            rets[label] = result.equity.pct_change().iloc[first + 1:]
    return pd.DataFrame(rows).set_index("label"), rets


def with_significance(table: pd.DataFrame, rets: dict, reference: str, n_boot: int = 2000,
                      block_days: float = 21.0) -> pd.DataFrame:
    """Adds the Sharpe gap to the reference row and its p-value."""
    table = table.copy()
    gaps, ps = [], []
    for label in table.index:
        if label == reference:
            gaps.append(0.0)
            ps.append(float("nan"))
            continue
        t = significance.sharpe_diff_test(rets[label], rets[reference], n_boot=n_boot, block_days=block_days)
        gaps.append(t["diff"])
        ps.append(t["p_value"])
    table["sharpe_vs_ref"] = gaps
    table["p_value"] = ps
    return table


def format_table(table: pd.DataFrame) -> str:
    out = pd.DataFrame({
        "rebalance": table["rebalance"],
        "band": table["band"].map("{:.1%}".format),
        "cagr": table["cagr"].map("{:+.1%}".format),
        "vol": table["volatility"].map("{:.1%}".format),
        "sharpe": table["sharpe"].map("{:.2f}".format),
        "max_dd": table["max_drawdown"].map("{:+.1%}".format),
        "turnover/yr": table["turnover"].map("{:.0%}".format),
        "costs/yr": table["costs_yr"].map("{:.2%}".format),
        "trade days/yr": table["trade_days_yr"].map("{:.0f}".format),
        "sharpe vs ref": table["sharpe_vs_ref"].map("{:+.2f}".format),
        "p": table["p_value"].map(lambda p: "ref" if pd.isna(p) else f"{p:.2f}"),
    })
    return out.to_string(index=False)
