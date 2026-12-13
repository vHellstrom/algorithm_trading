"""
Run a backtest from a config file:

    python -m algo run configs/min_variance_us10.yaml [--no-save]
    python -m algo tune configs/top30_2014.yaml          (walk-forward tuning, see algo/walkforward.py)
    python -m algo valuation data/algo/valuation/watchlist.yaml [--backtest]   (see algo/valuation.py)

Fetches missing prices from Yahoo into the shared store, runs the strategy and
its benchmarks through the same engine from the same first day, prints a
comparison and saves each run to data/algo/runs.db.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from algo import (
    fundamentals,
    metrics,
    rebalance,
    runs,
    signals,
    significance,
    valuation,
    walkforward,
)
from algo.data import large_moves, load_panel
from algo.engine import EngineConfig, run
from algo.strategies import REGISTRY, EqualWeight, ValuationBand
from core.prices import fetch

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


def engine_config(cfg: dict, panel) -> tuple[EngineConfig, float]:
    """
    The engine settings, with a currency fee added to `cost_bps` for every ticker
    quoted in another currency than the base (`fx_fee_bps`: the broker converts on
    every buy and every sell). Returns the config and the average cost over the
    universe as a fraction, which the optimizers' turnover penalty uses.
    """
    block = dict(cfg.get("engine", {}))
    fx_fee = float(block.pop("fx_fee_bps", 0.0))
    engine_cfg = EngineConfig(**block)
    if fx_fee:
        engine_cfg.cost_bps_by_ticker = {
            t: engine_cfg.cost_bps + (fx_fee if ccy.upper() != panel.base_currency else 0.0)
            for t, ccy in panel.currencies.items()
        }
    by_ticker = engine_cfg.cost_bps_by_ticker or {}
    universe = cfg["universe"]
    mean_bps = sum(by_ticker.get(t, engine_cfg.cost_bps) for t in universe) / len(universe)
    return engine_cfg, mean_bps / 10_000


def _cost_line(engine_cfg: EngineConfig, cfg: dict, trading_cost: float) -> str:
    fx_fee = cfg.get("engine", {}).get("fx_fee_bps", 0)
    text = f"Trading cost {engine_cfg.cost_bps:g} bps per side"
    if fx_fee:
        text += f" + {fx_fee:g} bps currency fee on non-base-currency stocks (average {trading_cost * 10_000:.1f} bps)"
    return text + f", no-trade band {engine_cfg.band:.0%}. "


def _load(cfg: dict, start, end):
    """
    The panel for a config. With `drop_unusable: true` in the config, tickers without
    usable history are left out: `cfg["universe"]` is narrowed to what loaded and the
    reasons are kept in `cfg["_dropped"]` for the report.
    """
    universe = cfg["universe"]
    benchmark_tickers = [b["ticker"] for b in cfg.get("benchmarks", []) if "ticker" in b]
    panel = load_panel(list(dict.fromkeys(universe + benchmark_tickers)), start, end,
                       base_currency=cfg.get("base_currency"), drop_unusable=bool(cfg.get("drop_unusable")))
    lost_benchmarks = [t for t in benchmark_tickers if t in panel.dropped]
    if lost_benchmarks:
        raise SystemExit(f"Benchmark tickers without usable data: {lost_benchmarks}")
    cfg["universe"] = [t for t in universe if t not in panel.dropped]
    cfg["_dropped"] = dict(panel.dropped)
    return panel


def _dropped_lines(cfg: dict) -> list[str]:
    dropped = cfg.get("_dropped") or {}
    if not dropped:
        return []
    return [f"Left out ({len(dropped)}, no usable history from the start date): "
            + ", ".join(f"{t} {why}" for t, why in dropped.items())]


def run_config(path: Path, save: bool = True) -> str:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    universe = cfg["universe"]
    end = cfg.get("end") or date.today().isoformat()
    panel = _load(cfg, cfg["start"], end)
    universe = cfg["universe"]  # narrowed if drop_unusable left tickers out
    engine_cfg, trading_cost = engine_config(cfg, panel)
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
        f" ({filled_days} days with a forward-filled price), currency {panel.base_currency}"
        + (f" (converted from {', '.join(sorted(set(panel.currencies.values())))})" if len(set(panel.currencies.values())) > 1 else ""),
        "Exits (prices stop, sold at the last price): "
        + (", ".join(f"{t} after {d.date()}" for t, d in panel.exits.items()) or "none"),
        _large_moves_line(panel.prices[universe]),
        *_dropped_lines(cfg),
        "",
        metrics.format_table(table),
        *_significance_lines(cfg, {r.strategy: metrics.invested_period(r).pct_change().dropna() for r in results}),
        "",
        _cost_line(engine_cfg, cfg, trading_cost)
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


def _significance_lines(cfg: dict, columns: dict) -> list[str]:
    opts = cfg.get("significance") or {}
    bench = significance.pick_benchmark(columns, opts.get("benchmark"))
    if bench is None or len(columns) < 2:
        return []
    n_boot, block = int(opts.get("n_boot", 2000)), float(opts.get("block_days", 21))
    table = significance.sharpe_table(columns, bench, n_boot=n_boot, block_days=block, seed=int(opts.get("seed", 0)))
    return ["", significance.format_sharpe_table(table, bench, block, n_boot)]


def _large_moves_line(prices) -> str:
    hits = large_moves(prices)
    if hits.empty:
        return "One-day moves over 25 %: none"
    listed = ", ".join(f"{r.ticker} {r.date.date()} {r.move:+.0%}" for r in hits.itertuples())
    return f"One-day moves over 25 % (check for unadjusted spin-offs or bad data): {listed}"


def tune_config(path: Path, progress=None) -> str:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    tuning = cfg["tuning"]
    universe = cfg["universe"]
    end = cfg.get("end") or date.today().isoformat()
    panel = _load(cfg, tuning.get("start", cfg["start"]), end)
    universe = cfg["universe"]  # narrowed if drop_unusable left tickers out
    engine_cfg, trading_cost = engine_config(cfg, panel)
    specs = {s["type"]: s for s in (cfg.get("strategies") or [cfg["strategy"]])}
    grids = tuning["grids"]
    lookbacks = [build_strategy(s, trading_cost).lookback for s in specs.values()]
    lookbacks += [lb for g in grids.values() for lb in g.get("lookback", [])]
    # Every grid point, the untuned settings and the benchmarks start trading on the same day.
    engine_cfg = walkforward.with_first_decision(engine_cfg, max(lookbacks))
    trading_starts = panel.prices.index[engine_cfg.first_decision + 1]
    folds = walkforward.make_folds(panel.prices.index, trading_starts, int(tuning["first_test_year"]))
    if not folds:
        raise SystemExit("No test years: first_test_year is after the data ends.")

    def build(spec):
        return build_strategy(spec, trading_cost)

    prices = panel.prices[universe]
    wf_results, columns = [], {}
    for kind, grid in grids.items():
        if progress:
            progress(f"{kind}: {len(walkforward.expand_grid(grid))} parameter sets over {len(prices)} days")
        grid_runs = walkforward.run_grid(prices, build, specs.get(kind, {"type": kind}), grid, engine_cfg, progress)
        wf = walkforward.walk_forward(kind, grid_runs, folds, trading_cost * 10_000)
        wf_results.append(wf)
        columns[f"{kind}_wf"] = wf.returns
        best, best_rets = walkforward.hindsight_best(wf)
        columns[f"{kind}_best"] = best_rets
        if kind in specs:
            columns[f"{kind}_cfg"] = walkforward.oos_slice(run(prices, build(specs[kind]), engine_cfg), folds)
    for bench in cfg.get("benchmarks", []):
        b = build_strategy(bench, trading_cost)
        cols = [bench["ticker"]] if "ticker" in bench else universe
        label = f"{b.name}_{bench['ticker']}" if "ticker" in bench else b.name
        columns[label] = walkforward.oos_slice(run(panel.prices[cols], b, engine_cfg), folds)

    table = pd.DataFrame({k: metrics.returns_stats(v) for k, v in columns.items()})
    folds_df = walkforward.fold_table(wf_results)
    hindsight = {wf.strategy: walkforward.hindsight_best(wf)[0] for wf in wf_results}
    lines = [
        f"{path.stem} walk-forward: train on all years before each test year, test {folds[0].test_year}"
        f" to {folds[-1].test_year}, pick by Sharpe of daily net returns, cost {trading_cost * 10_000:.1f} bps per side on average.",
        f"Trading starts {trading_starts.date()} for every run (longest look-back in the grid).",
        *_dropped_lines(cfg),
        "",
        "Out-of-sample years only:",
        metrics.format_table(table),
        "",
        "_wf = parameters picked on past years only (tradable). _cfg = the config's own settings, never tuned.",
        "_best = the one parameter set that did best on the test years themselves (hindsight, not tradable):",
        *[f"  {k}: " + ", ".join(f"{a}={v}" for a, v in p) for k, p in hindsight.items()],
        "",
        "Choice per test year:",
        folds_df.to_string(index=False, formatters={"train_sharpe": "{:.2f}".format, "test_return": "{:+.1%}".format}),
        # Only the tradable paths: _best is hindsight and _cfg is a fixed setting already inside the _wf grid.
        *_significance_lines(cfg, {k: v for k, v in columns.items() if not k.endswith(("_best", "_cfg"))}),
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


DEFAULT_SIGNALS = [(252, 21), (126, 21), (21, 0)]


def signal_config(path: Path) -> str:
    """Monthly IC and top-minus-bottom tests of momentum on the config's universe (algo.signals)."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    universe = cfg["universe"]
    tuning = cfg.get("tuning", {})
    end = cfg.get("end") or date.today().isoformat()
    panel = _load(cfg, tuning.get("start", cfg["start"]), end)
    universe = cfg["universe"]  # narrowed if drop_unusable left tickers out
    prices = panel.prices[universe]
    split = tuning.get("first_test_year")
    specs = (cfg.get("signal_test") or {}).get("signals") or DEFAULT_SIGNALS
    results = {}
    for lookback, skip in specs:
        months, skip_months = round(lookback / 21), round(skip / 21)
        label = f"{months}-{skip_months} momentum" if lookback > 21 else f"{months}-month return"
        results[label] = signals.monthly_stats(signals.monthly_panel(prices, int(lookback), int(skip)))
    quality_line = None
    facts = fundamentals.load(universe)
    if len(facts) >= signals.MIN_STOCKS:
        ends = signals.month_ends(prices.index)
        tables = {t: fundamentals.ratios(fundamentals.annual_table(f)) for t, f in facts.items()}
        frames = fundamentals.point_in_time(tables, ends)
        composite = fundamentals.quality_scores(frames)
        results["quality (composite)"] = signals.monthly_stats(signals.scores_panel(prices, composite))
        for name, frame in frames.items():
            results[f"  {name}"] = signals.monthly_stats(signals.scores_panel(prices, frame))
        scored = composite.notna().sum(axis=1)
        quality_line = (f"Quality: SEC 10-K figures for {len(facts)} of {len(universe)} stocks, each used from the day after"
                        f" it was filed; a typical month scores {int(scored[scored > 0].median())} stocks.")
    elif facts:
        quality_line = f"Quality: only {len(facts)} stocks have SEC figures (need {signals.MIN_STOCKS}); run `python -m algo fundamentals {path}`."
    yearly_for = [next(iter(results))] + (["quality (composite)"] if "quality (composite)" in results else [])
    lines = [
        f"{path.stem}: {len(universe)} stocks, prices {prices.index[0].date()} to {prices.index[-1].date()} in {panel.base_currency}."
        " Each month end, stocks are scored on past returns and compared with their next-month return.",
        *_dropped_lines(cfg),
        "",
        signals.format_report(results, int(split) if split else None),
        "",
        "mean IC = average rank correlation between score and next-month return (0 = no information; positive = high scores did better).",
        "IC t and spread t: |t| above about 2 is unlikely to be luck. top-bottom /yr = top third minus bottom third, before costs.",
        "1-month return is the short-term reversal check: a negative IC there means last month's winners tended to fall back.",
        *([quality_line] if quality_line else []),
        *[part for label in yearly_for for part in (
            "", f"By year, {label}:",
            signals.by_year(results[label]).to_string(
                formatters={"mean_ic": "{:+.3f}".format, "hit_rate": "{:.0%}".format, "spread_yr": "{:+.1%}".format}))],
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


def fundamentals_config(path: Path) -> str:
    """Download SEC company facts for a config's universe (needs SEC_USER_AGENT)."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    ciks = (cfg.get("fundamentals") or {}).get("cik")
    status = fundamentals.fetch(cfg["universe"], ciks=ciks, progress=lambda m: print(m, file=sys.stderr, flush=True))
    ok = sum(v == "ok" for v in status.values())
    missing = {t: v for t, v in status.items() if v != "ok"}
    lines = [f"SEC company facts: {ok} of {len(status)} stocks saved to {fundamentals.fundamentals_dir()}."]
    lines += [f"  {t}: {v}" for t, v in missing.items()]
    if missing:
        lines.append("Non-US companies file no 10-K, so they have no SEC figures; the quality test uses the rest.")
    return "\n".join(lines)


def rebalance_config(path: Path, progress=None) -> str:
    """Each strategy at several rebalancing intervals and no-trade bands (algo.rebalance)."""
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    opts = cfg.get("rebalance_test") or {}
    end = cfg.get("end") or date.today().isoformat()
    panel = _load(cfg, cfg["start"], end)
    universe = cfg["universe"]  # narrowed if drop_unusable left tickers out
    engine_cfg, trading_cost = engine_config(cfg, panel)
    configured = cfg.get("strategies") or [cfg["strategy"]]
    wanted = opts.get("strategies") or ["equal_weight"] + [s["type"] for s in configured]
    by_type = {s["type"]: s for s in configured}
    specs = [by_type.get(t, {"type": t}) for t in dict.fromkeys(wanted)]
    intervals = [int(i) for i in opts.get("intervals", rebalance.DEFAULT_INTERVALS)]
    bands = [float(b) for b in opts.get("bands", [engine_cfg.band])]
    lookback = max(build_strategy(s, trading_cost).lookback for s in specs)
    engine_cfg = walkforward.with_first_decision(engine_cfg, lookback)
    prices = panel.prices[universe]
    reference = f"{rebalance.interval_name(min(intervals))}, band {bands[0]:.1%}"

    def build(spec):
        return build_strategy(spec, trading_cost)

    sections = []
    for spec in specs:
        if progress:
            progress(f"{spec['type']}: {len(intervals) * len(bands)} runs")
        table, rets = rebalance.compare_intervals(prices, spec, build, engine_cfg, intervals, bands, progress)
        table = rebalance.with_significance(table, rets, reference)
        sections += ["", f"{spec['type']} (ref = {reference}):", rebalance.format_table(table)]
    trading_starts = prices.index[engine_cfg.first_decision + 1]
    lines = [
        (f"{path.stem}: {len(universe)} tickers, trading {trading_starts.date()} to {prices.index[-1].date()},"
         f" cost {trading_cost * 10_000:.1f} bps per side on average, currency {panel.base_currency}."),
        *_dropped_lines(cfg),
        *sections,
        "",
        "rebalance = how often the strategy sets new targets; band = trade only if a weight is that far from target.",
        ("costs/yr = trading costs as a share of portfolio value per year. sharpe vs ref and p: paired block bootstrap"
         " against the ref row (p below 0.05 = unlikely to be luck)."),
        "Penalised optimizers get holding_days = the interval, so their cost penalty matches how long a decision stands.",
        "",
        DISCLAIMER,
    ]
    return "\n".join(lines)


def _watchlist(cfg: dict) -> list[tuple[str, str]]:
    """(ticker, multiple) pairs from `stocks:` (a plain ticker means P/E)."""
    out = []
    for item in cfg["stocks"]:
        if isinstance(item, str):
            out.append((item, "pe"))
        else:
            out.append((item["ticker"], item.get("multiple", "pe")))
    tickers = [t for t, _ in out]
    if len(tickers) != len(set(tickers)):
        raise SystemExit("A ticker is listed twice under stocks.")
    return out


def valuation_config(path: Path, backtest: bool = False, progress=None) -> str:
    """
    Where each watchlist stock's multiple sits in its own trailing range, with the
    implied buy and sell prices; with `backtest`, the band rule against holding the
    same stocks (algo.valuation, algo.strategies.valuation_band).
    """
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings = valuation.BandSettings.from_config(cfg.get("bands") or {})
    rows = valuation.read_fundamentals((path.parent / cfg["fundamentals"]).resolve())
    start, end = cfg["start"], cfg.get("end") or date.today().isoformat()
    stocks, problems = [], []
    for ticker, multiple in _watchlist(cfg):
        try:
            inst = fetch.get_instrument(ticker, start, end)
        except fetch.DataError as exc:
            problems.append(f"  {ticker}: no prices ({exc})")
            continue
        mine = rows[rows["ticker"] == ticker]
        if mine.empty:
            problems.append(f"  {ticker}: no rows in the EPS file")
        stocks.append(valuation.stock_bands(ticker, inst.prices, mine, multiple, settings, inst.currency))
    if not stocks:
        raise SystemExit("No watchlist stock has prices.")
    unknown = sorted(set(rows["ticker"]) - {t for t, _ in _watchlist(cfg)})
    lines = [
        f"{path.stem}: {len(stocks)} stocks. Each multiple against its own last {settings.window_years:g} years"
        f" (at least {settings.min_years:g}); cheap below the {settings.buy_below:.0%} percentile, rich above {settings.sell_above:.0%}.",
        "",
        valuation.format_status(valuation.status(stocks, settings)),
        *(["", "Not tracked:", *problems] if problems else []),
        *([f"In the EPS file but not on the watchlist: {', '.join(unknown)}"] if unknown else []),
        "",
        "buy below / sell above = the p20 / p80 multiple times today's TTM EPS (or book value): fixed until the next report,",
        "so they can be set as price alerts. EPS 1y = TTM EPS against a year earlier. Prices are unadjusted for dividends.",
    ]
    if backtest:
        lines += ["", *_valuation_backtest(cfg, stocks, settings, start, end)]
    lines += ["", DISCLAIMER]
    return "\n".join(lines)


def _valuation_backtest(cfg: dict, stocks, settings, start, end) -> list[str]:
    opts = cfg.get("backtest") or {}
    tickers = [s.ticker for s in stocks]
    panel = load_panel(tickers, start, end, base_currency=cfg.get("base_currency"),
                       drop_unusable=bool(opts.get("drop_unusable", True)))
    kept = [s for s in stocks if s.ticker in panel.prices.columns]
    prices = panel.prices[[s.ticker for s in kept]]
    pct = pd.DataFrame({s.ticker: s.table["pct"] for s in kept})
    pct = pct.reindex(pct.index.union(prices.index)).ffill().reindex(prices.index)
    states = valuation.hold_states(pct, settings.buy_below, settings.sell_above)
    has_band = pct.notna().any(axis=1).to_numpy()
    if not has_band.any() or has_band.argmax() >= len(prices) - 2:
        return [f"Backtest: no stock has {settings.min_years:g} years of multiples inside {start} to {end}."]
    engine_cfg, _ = engine_config({**cfg, "universe": list(prices.columns)}, panel)
    # Both start on the first day any band exists, so the warm-up years count for neither.
    engine_cfg.first_decision = int(has_band.argmax())
    hold_days = int(opts.get("benchmark_rebalance_days", 252))
    band_run = run(prices, ValuationBand(states, core=float(opts.get("core", 0.0))), engine_cfg)
    hold = run(prices, EqualWeight(rebalance_days=hold_days), engine_cfg)
    hold.strategy = "hold_all"
    results = [band_run, hold]
    table = metrics.compare(results)
    live = states.iloc[engine_cfg.first_decision:]
    stats = valuation.trade_stats(live)
    zones = valuation.zone_returns(kept, panel.prices, settings)
    return [
        f"Backtest {prices.index[engine_cfg.first_decision + 1].date()} to {prices.index[-1].date()}, {prices.shape[1]} stocks,"
        f" each with a 1/{states.shape[1]} sleeve, currency {panel.base_currency}. valuation_band: in below p{settings.buy_below * 100:.0f},"
        f" out above p{settings.sell_above * 100:.0f} (keeping {float(opts.get('core', 0.0)):.0%} of the sleeve), cash at 0 %."
        f" hold_all: the same stocks at 1/N, reset every {hold_days} days.",
        *_dropped_lines({"_dropped": panel.dropped}),
        "",
        metrics.format_table(table),
        *_significance_lines({"significance": {"benchmark": "hold_all", **(cfg.get("significance") or {})}},
                             {r.strategy: metrics.invested_period(r).pct_change().dropna() for r in results}),
        "",
        f"Signals: in the market {stats['time_in_market']:.0%} of stock-days, {stats['entries']} entries,"
        f" {stats['round_trips']} completed round trips, {stats['avg_days_held']:.0f} trading days held on average."
        if stats["entries"] else "Signals: no stock was ever cheap enough to buy.",
        "",
        "Next 12-month total return by zone (month-end samples, pooled; overlapping, so descriptive only):",
        (zones.to_string(formatters={"mean": "{:+.1%}".format, "median": "{:+.1%}".format, "vs_own_avg": "{:+.1%}".format})
         if not zones.empty else "  no samples yet"),
        "vs_own_avg = minus that stock's own average 12-month return, so a stock that is often cheap and also grew fast isn't counted as evidence.",
        "Few cycles per stock: read this as a check that the rule behaves sensibly, not as proof of an edge.",
    ]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m algo")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run a backtest config")
    p_run.add_argument("config", type=Path)
    p_run.add_argument("--no-save", action="store_true")
    p_tune = sub.add_parser("tune", help="walk-forward tuning of a config's `tuning` block")
    p_tune.add_argument("config", type=Path)
    p_signal = sub.add_parser("signal", help="does momentum predict next month's returns in a config's universe?")
    p_signal.add_argument("config", type=Path)
    p_fund = sub.add_parser("fundamentals", help="download SEC 10-K figures for a config's universe (set SEC_USER_AGENT)")
    p_fund.add_argument("config", type=Path)
    p_reb = sub.add_parser("rebalance", help="compare rebalancing intervals and no-trade bands")
    p_reb.add_argument("config", type=Path)
    p_val = sub.add_parser("valuation", help="watchlist multiples against their own history, buy/sell prices")
    p_val.add_argument("config", type=Path)
    p_val.add_argument("--backtest", action="store_true", help="also test the band rule against holding the stocks")
    args = parser.parse_args(argv)
    if args.command == "run":
        print(run_config(args.config, save=not args.no_save))
    elif args.command == "tune":
        print(tune_config(args.config, progress=lambda m: print(m, file=sys.stderr, flush=True)))
    elif args.command == "signal":
        print(signal_config(args.config))
    elif args.command == "rebalance":
        print(rebalance_config(args.config, progress=lambda m: print(m, file=sys.stderr, flush=True)))
    elif args.command == "valuation":
        print(valuation_config(args.config, backtest=args.backtest))
    elif args.command == "fundamentals":
        print(fundamentals_config(args.config))


if __name__ == "__main__":
    main()
