"""
Run a backtest from a config file:

    python -m algo run configs/min_variance_us10.yaml [--no-save]

Fetches missing prices from Yahoo into the shared store, runs the strategy and
its benchmarks through the same engine from the same first day, prints a
comparison and saves each run to data/algo/runs.db.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import yaml

from algo import metrics, runs
from algo.data import large_moves, load_panel
from algo.engine import EngineConfig, run
from algo.strategies import REGISTRY

DISCLAIMER = "Personal research tool, not financial advice."


def build_strategy(spec: dict, trading_cost: float | None = None):
    """A strategy from its config block. Strategies with a `trading_cost` field get the
    engine's cost unless the block sets its own, so the optimizer's penalty and the
    simulated cost come from one number."""
    spec = dict(spec)
    kind = spec.pop("type")
    cls = REGISTRY[kind]
    if trading_cost is not None and "trading_cost" in getattr(cls, "__dataclass_fields__", {}):
        spec.setdefault("trading_cost", trading_cost)
    return cls(**spec)


def run_config(path: Path, save: bool = True) -> str:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    universe = cfg["universe"]
    benchmark_tickers = [b["ticker"] for b in cfg.get("benchmarks", []) if "ticker" in b]
    end = cfg.get("end") or date.today().isoformat()
    panel = load_panel(list(dict.fromkeys(universe + benchmark_tickers)), cfg["start"], end)

    engine_cfg = EngineConfig(**cfg.get("engine", {}))
    trading_cost = engine_cfg.cost_bps / 10_000
    specs = cfg.get("strategies") or [cfg["strategy"]]
    strategies = [build_strategy(s, trading_cost) for s in specs]
    # Every run starts trading on the same day: the first day all strategies can decide.
    engine_cfg.first_decision = engine_cfg.first_decision or max(s.lookback for s in strategies)

    results = [run(panel.prices[universe], s, engine_cfg) for s in strategies]
    for bench in cfg.get("benchmarks", []):
        b = build_strategy(bench, trading_cost)
        columns = [bench["ticker"]] if "ticker" in bench else universe
        results.append(run(panel.prices[columns], b, engine_cfg))
        if "ticker" in bench:
            results[-1].strategy = f"{b.name}_{bench['ticker']}"

    table = metrics.compare(results)
    if save:
        for r in results:
            runs.save(r, cfg, table[r.strategy].to_dict(), config_name=path.stem)
    filled_days = int(panel.filled.any(axis=1).sum())
    lines = [
        f"{path.stem}: {len(universe)} tickers, prices {panel.prices.index[0].date()} to {panel.prices.index[-1].date()}"
        f" ({filled_days} days with a forward-filled price), currency {next(iter(panel.currencies.values()))}",
        "Exits (prices stop, sold at the last price): "
        + (", ".join(f"{t} after {d.date()}" for t, d in panel.exits.items()) or "none"),
        _large_moves_line(panel.prices[universe]),
        "",
        metrics.format_table(table),
        "",
        f"Trading cost {engine_cfg.cost_bps:g} bps per side, no-trade band {engine_cfg.band:.0%}. "
        + "; ".join(f"{s.name} penalty {s.penalty:.4f}/yr per unit turnover" for s in strategies if hasattr(s, "penalty")),
        "",
        *[
            f"Final weights ({r.strategy}): "
            + ", ".join(f"{t} {w:.0%}" for t, w in r.weights.iloc[-1].sort_values(ascending=False).items() if w > 0.005)
            for r in results[: len(strategies)]
        ],
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


def _large_moves_line(prices) -> str:
    hits = large_moves(prices)
    if hits.empty:
        return "One-day moves over 25 %: none"
    listed = ", ".join(f"{r.ticker} {r.date.date()} {r.move:+.0%}" for r in hits.itertuples())
    return f"One-day moves over 25 % (check for unadjusted spin-offs or bad data): {listed}"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m algo")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run a backtest config")
    p_run.add_argument("config", type=Path)
    p_run.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run":
        print(run_config(args.config, save=not args.no_save))


if __name__ == "__main__":
    main()
