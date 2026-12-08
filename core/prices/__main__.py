"""
Command line for the shared price store.

    python -m core.prices fetch [--tickers-from MODULE:FUNCTION] [--since 4y|YYYY-MM-DD] [--skip-fetched-within MINUTES] [TICKER ...]
    python -m core.prices last-date [--tickers-from MODULE:FUNCTION] [TICKER ...]
    python -m core.prices stage-in
    python -m core.prices stage-out

`--tickers-from` names a function that returns the ticker list, for example
`investor.prices_tickers:all_tickers`. It is loaded by name at run time, which
is how `core` can use the investor tools' ticker set without importing them.
"""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

from . import fetch, stage, store

STOCKHOLM = ZoneInfo("Europe/Stockholm")


def parse_since(text: str, today: date) -> str:
    """'4y' -> that many years before `today`; 'YYYY-MM-DD' is taken as given."""
    match = re.fullmatch(r"(\d+)y", text.strip().lower())
    if match:
        return store.to_iso(pd.Timestamp(today) - pd.DateOffset(years=int(match.group(1))))
    try:
        return date.fromisoformat(text.strip()).isoformat()
    except ValueError:
        raise argparse.ArgumentTypeError(f"--since must look like 4y or 2022-01-31, not {text!r}") from None


def load_tickers(spec: str) -> list[str]:
    module_name, _, function_name = spec.partition(":")
    if not module_name or not function_name:
        raise SystemExit(f"--tickers-from must look like package.module:function, not {spec!r}")
    function = getattr(importlib.import_module(module_name), function_name)
    return list(function())


def _tickers(args) -> list[str]:
    tickers = load_tickers(args.tickers_from) if args.tickers_from else []
    return list(dict.fromkeys(tickers + args.tickers))


def fetched_within(tickers: list[str], minutes: float) -> list[str]:
    """The tickers the store fetched in the last `minutes` (wall clock; fetch_log.updated_at is UTC)."""
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=minutes)).strftime("%Y-%m-%d %H:%M:%S")
    with store.connect() as conn:
        recent = {key for (key,) in conn.execute("SELECT key FROM fetch_log WHERE updated_at >= ?", (cutoff,))}
    return [t for t in tickers if t in recent]


def _fetch(args, download, lookup_meta, now) -> int:
    tickers = _tickers(args)
    if not tickers:
        print("No tickers: pass TICKER arguments or --tickers-from.")
        return 2
    if args.skip_fetched_within:
        # A scheduled run's part may be stopped at its time limit and run again; don't fetch twice.
        recent = fetched_within(tickers, args.skip_fetched_within)
        if recent:
            tickers = [t for t in tickers if t not in recent]
            print(f"{len(recent)} tickers were fetched in the last {args.skip_fetched_within:g} minutes, skipped.")
        if not tickers:
            print("Nothing left to fetch.")
            return 0
    today = (now or datetime.now(timezone.utc)).astimezone(STOCKHOLM).date()
    since = parse_since(args.since, today) if args.since else None
    result = fetch.fetch_many(tickers, since=since, download=download, lookup_meta=lookup_meta, now=now)

    print(f"{len(result.rows_added)} of {len(tickers)} tickers stored, "
          f"{sum(result.rows_added.values())} new rows.")
    if result.refetched:
        print("full history re-downloaded after a dividend or split: " + ", ".join(result.refetched))
    if result.failed:
        print(f"{len(result.failed)} without data:")
        for ticker, reason in sorted(result.failed.items()):
            print(f"  {ticker}: {reason}")
    return 0 if result.rows_added else 1


def _last_date(args) -> int:
    tickers = _tickers(args)
    with store.connect() as conn:
        if not tickers:
            tickers = [row[0] for row in conn.execute("SELECT key FROM fetch_log")]
        stamp = store.last_fetch_at(conn, tickers)
    if stamp is None:
        print("none")
        return 1
    fetched = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    print(fetched.astimezone(STOCKHOLM).date().isoformat())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m core.prices", description=__doc__.strip().split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    fetch_cmd = commands.add_parser("fetch", help="download new prices into the store")
    fetch_cmd.add_argument("--tickers-from", metavar="MODULE:FUNCTION")
    fetch_cmd.add_argument("--since", help="start for tickers new to the store: 4y or YYYY-MM-DD (default 4y)")
    fetch_cmd.add_argument("--skip-fetched-within", type=float, metavar="MINUTES",
                           help="leave out tickers the store fetched in the last MINUTES (resuming a stopped run)")
    fetch_cmd.add_argument("tickers", nargs="*", metavar="TICKER")

    last_cmd = commands.add_parser(
        "last-date", help="date (Europe/Stockholm) of the oldest fetch among the tickers; all stored ones if none given"
    )
    last_cmd.add_argument("--tickers-from", metavar="MODULE:FUNCTION")
    last_cmd.add_argument("tickers", nargs="*", metavar="TICKER")

    commands.add_parser("stage-in", help="scheduled runs: copy prices.db to this machine's own disk before the run")
    commands.add_parser("stage-out", help="scheduled runs: copy the staged price store back before the run ends")
    return parser


def main(argv=None, *, download=None, lookup_meta=None, now=None) -> int:
    """`download`, `lookup_meta` and `now` are test hooks; the command line leaves them out."""
    args = build_parser().parse_args(argv)
    if args.command == "fetch":
        return _fetch(args, download, lookup_meta, now)
    if args.command == "stage-in":
        return stage.stage_in()
    if args.command == "stage-out":
        return stage.stage_out()
    return _last_date(args)


if __name__ == "__main__":
    sys.exit(main())
