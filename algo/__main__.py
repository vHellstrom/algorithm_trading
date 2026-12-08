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
from algo.data import load_panel
from algo.engine import EngineConfig, run
from algo.strategies import REGISTRY

DISCLAIMER = "Personal research tool, not financial advice."


def build_strategy(spec: dict):
    spec = dict(spec)
    kind = spec.pop("type")
    return REGISTRY[kind](**spec)


def run_config(path: Path, save: bool = True) -> str:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    universe = cfg["universe"]
    benchmark_tickers = [b["ticker"] for b in cfg.get("benchmarks", []) if "ticker" in b]
    end = cfg.get("end") or date.today().isoformat()
    panel = load_panel(list(dict.fromkeys(universe + benchmark_tickers)), cfg["start"], end)

    strategy = build_strategy(cfg["strategy"])
    engine_cfg = EngineConfig(**cfg.get("engine", {}))
    # Every run starts trading on the same day: the main strategy's first decision.
    engine_cfg.first_decision = engine_cfg.first_decision or strategy.lookback

    results = [run(panel.prices[universe], strategy, engine_cfg)]
    for bench in cfg.get("benchmarks", []):
        b = build_strategy(bench)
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
        "",
        metrics.format_table(table),
        "",
        f"Final weights ({results[0].strategy}): "
        + ", ".join(f"{t} {w:.0%}" for t, w in results[0].weights.iloc[-1].sort_values(ascending=False).items() if w > 0.005),
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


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
