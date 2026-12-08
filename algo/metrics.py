"""
Performance measures for a run. Measured from the first trade, so the warm-up
period (all cash) doesn't dilute the figures.

finance_hub's metrics.py is built around its deposit-based BacktestResult (IRR,
monthly saving); a strategy run has one lump sum and no deposits, so the
formulas here are the plain time-weighted ones, plus turnover and cost drag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from algo.engine import RunResult

TRADING_DAYS = 252


def invested_period(result: RunResult) -> pd.Series:
    first_trade = result.trades["date"].min() if len(result.trades) else result.equity.index[0]
    return result.equity.loc[first_trade:]


def max_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min())


def summarise(result: RunResult, risk_free: float = 0.0) -> dict:
    eq = invested_period(result)
    rets = eq.pct_change().dropna()
    years = len(rets) / TRADING_DAYS
    total = eq.iloc[-1] / eq.iloc[0] - 1
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 else np.nan
    vol = rets.std() * np.sqrt(TRADING_DAYS)
    sharpe = (rets.mean() * TRADING_DAYS - risk_free) / vol if vol > 0 else np.nan
    traded = result.trades["value"].sum() if len(result.trades) else 0.0
    # Turnover: one-way traded value over average portfolio value, per year, excluding the initial buy.
    first_buy = result.trades.loc[result.trades["date"] == result.trades["date"].min(), "value"].sum() if len(result.trades) else 0.0
    turnover = (traded - first_buy) / eq.mean() / 2 / years if years > 0 else np.nan
    return {
        "start": eq.index[0].date().isoformat(),
        "end": eq.index[-1].date().isoformat(),
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown(eq),
        "turnover_per_year": turnover,
        "costs_paid": float(result.costs.sum()),
        "trading_days_with_trades": int(result.trades["date"].nunique()) if len(result.trades) else 0,
    }


def compare(results: list[RunResult]) -> pd.DataFrame:
    return pd.DataFrame({r.strategy: summarise(r) for r in results})


def format_table(table: pd.DataFrame) -> str:
    pct = {"total_return", "cagr", "volatility", "max_drawdown", "turnover_per_year"}
    rows = []
    for key, row in table.iterrows():
        if key in pct:
            rows.append([key] + [f"{v:+.1%}" if key in {"total_return", "cagr", "max_drawdown"} else f"{v:.1%}" for v in row])
        elif key == "sharpe":
            rows.append([key] + [f"{v:.2f}" for v in row])
        elif key == "costs_paid":
            rows.append([key] + [f"{v:,.0f}" for v in row])
        else:
            rows.append([key] + [str(v) for v in row])
    header = [""] + list(table.columns)
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True)))  # noqa: E731
    return "\n".join([line(header)] + [line(r) for r in rows])


def returns_stats(returns: pd.Series, risk_free: float = 0.0) -> dict:
    """The same measures as `summarise`, from a daily net return series (e.g. a stitched walk-forward path)."""
    rets = returns.dropna()
    if rets.empty:
        return {"start": None, "end": None, "total_return": np.nan, "cagr": np.nan,
                "volatility": np.nan, "sharpe": np.nan, "max_drawdown": np.nan}
    equity = (1 + rets).cumprod()
    years = len(rets) / TRADING_DAYS
    total = equity.iloc[-1] - 1
    vol = rets.std() * np.sqrt(TRADING_DAYS)
    return {
        "start": rets.index[0].date().isoformat(),
        "end": rets.index[-1].date().isoformat(),
        "total_return": total,
        "cagr": (1 + total) ** (1 / years) - 1,
        "volatility": vol,
        "sharpe": (rets.mean() * TRADING_DAYS - risk_free) / vol if vol > 0 else np.nan,
        "max_drawdown": max_drawdown(pd.concat([pd.Series([1.0]), equity.reset_index(drop=True)])),
    }
