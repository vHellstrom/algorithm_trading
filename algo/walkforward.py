"""
Walk-forward tuning: choose each strategy's parameters using only the past, then
measure them on the year that follows.

Folds are anchored and yearly. For test year Y the training window runs from the
first trading day to the end of Y-1; every parameter set in the grid is scored on
that window (Sharpe of daily net returns) and the best one trades year Y. The test
years are stitched into one out-of-sample path.

Shortcut that keeps it fast: each parameter set is simulated once over the whole
period, and the folds slice those runs. That is exact for scoring, because a run's
first N years don't depend on anything after them. Where the chosen parameters
change between two years, the stitched path pays the cost of moving from one run's
holdings to the other's on the first day of the new year.

The report also shows the best parameters in hindsight (picked on the test years
themselves). The gap between that and the walk-forward result is a direct measure
of how much an in-sample backtest flatters a tuned strategy.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import pandas as pd

from algo import metrics
from algo.engine import EngineConfig, RunResult, run

Params = tuple[tuple[str, object], ...]


@dataclass
class Fold:
    test_year: int
    train: tuple[pd.Timestamp, pd.Timestamp]
    test: tuple[pd.Timestamp, pd.Timestamp]


@dataclass
class WalkForwardResult:
    strategy: str
    folds: list[Fold]
    choices: list[Params]          # the parameters picked for each fold
    train_scores: list[float]
    returns: pd.Series             # stitched out-of-sample daily net returns
    runs: dict[Params, RunResult]  # every grid point, full period


def expand_grid(grid: dict[str, list]) -> list[Params]:
    keys = sorted(grid)
    return [tuple(zip(keys, values, strict=True)) for values in itertools.product(*(grid[k] for k in keys))]


def make_folds(index: pd.DatetimeIndex, trading_starts: pd.Timestamp, first_test_year: int) -> list[Fold]:
    days = index[index >= trading_starts]
    years = sorted({d.year for d in days if d.year >= first_test_year})
    folds = []
    for year in years:
        test_days = days[days.year == year]
        train_days = days[days.year < year]
        if len(train_days) < 2 or len(test_days) < 2:
            continue
        folds.append(Fold(year, (train_days[0], train_days[-1]), (test_days[0], test_days[-1])))
    return folds


def net_returns(result: RunResult) -> pd.Series:
    return result.equity.pct_change().fillna(0.0)


def score(returns: pd.Series) -> float:
    vol = returns.std()
    return float(returns.mean() / vol) if vol > 0 else float("-inf")


def run_grid(prices: pd.DataFrame, build, base_spec: dict, grid: dict[str, list],
             engine_cfg: EngineConfig, progress=None) -> dict[Params, RunResult]:
    """`build(spec)` makes a strategy from a config block (algo.__main__.build_strategy)."""
    runs = {}
    points = expand_grid(grid)
    for i, params in enumerate(points, 1):
        spec = {**base_spec, **dict(params)}
        if progress:
            progress(f"  {spec['type']} {i}/{len(points)}: {dict(params)}")
        runs[params] = run(prices, build(spec), engine_cfg)
    return runs


def switch_cost(old: RunResult, new: RunResult, day_before: pd.Timestamp, cost_bps: float) -> float:
    """Fraction of portfolio value paid to move from `old`'s holdings to `new`'s at the close of `day_before`."""
    w_old = old.weights.loc[day_before]
    w_new = new.weights.loc[day_before]
    return float((w_new - w_old).abs().sum() * cost_bps / 10_000)


def walk_forward(name: str, runs: dict[Params, RunResult], folds: list[Fold], cost_bps: float) -> WalkForwardResult:
    rets = {p: net_returns(r) for p, r in runs.items()}
    choices, scores, pieces = [], [], []
    previous: Params | None = None
    for fold in folds:
        train_scores = {p: score(r.loc[fold.train[0]: fold.train[1]]) for p, r in rets.items()}
        best = max(train_scores, key=lambda p: (train_scores[p], p))
        piece = rets[best].loc[fold.test[0]: fold.test[1]].copy()
        if previous is not None and previous != best:
            piece.iloc[0] -= switch_cost(runs[previous], runs[best], fold.train[1], cost_bps)
        choices.append(best)
        scores.append(train_scores[best])
        pieces.append(piece)
        previous = best
    return WalkForwardResult(name, folds, choices, scores, pd.concat(pieces), runs)


def hindsight_best(result: WalkForwardResult) -> tuple[Params, pd.Series]:
    """The single parameter set that scored best on the out-of-sample years themselves (not tradable)."""
    start, end = result.folds[0].test[0], result.folds[-1].test[1]
    rets = {p: net_returns(r).loc[start:end] for p, r in result.runs.items()}
    best = max(rets, key=lambda p: (score(rets[p]), p))
    return best, rets[best]


def oos_slice(result: RunResult, folds: list[Fold]) -> pd.Series:
    return net_returns(result).loc[folds[0].test[0]: folds[-1].test[1]]


def fold_table(results: list[WalkForwardResult]) -> pd.DataFrame:
    rows = []
    for wf in results:
        for fold, params, train_score in zip(wf.folds, wf.choices, wf.train_scores, strict=True):
            test = wf.returns.loc[fold.test[0]: fold.test[1]]
            rows.append({
                "strategy": wf.strategy,
                "test_year": fold.test_year,
                "params": ", ".join(f"{k}={v}" for k, v in params),
                "train_sharpe": train_score * (metrics.TRADING_DAYS ** 0.5),
                "test_return": float((1 + test).prod() - 1),
            })
    return pd.DataFrame(rows)


def with_first_decision(cfg: EngineConfig, first: int) -> EngineConfig:
    return replace(cfg, first_decision=first)
