"""
Saves every run to SQLite (`data/algo/runs.db`), so a result can always be traced
back to the config and code version that produced it.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from algo.engine import RunResult
from core.paths import REPO_ROOT, data_root

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    git_commit TEXT,
    config_name TEXT,
    strategy TEXT NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS equity (run_id INTEGER, date TEXT, value REAL, PRIMARY KEY (run_id, date));
CREATE TABLE IF NOT EXISTS weights (run_id INTEGER, date TEXT, ticker TEXT, weight REAL, PRIMARY KEY (run_id, date, ticker));
CREATE TABLE IF NOT EXISTS trades (run_id INTEGER, date TEXT, ticker TEXT, units REAL, price REAL, value REAL);
"""


def default_path() -> Path:
    return data_root() / "algo" / "runs.db"


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def save(result: RunResult, config: dict, summary: dict, config_name: str = "", db_path: Path | None = None) -> int:
    path = Path(db_path or default_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.executescript(SCHEMA)
        cur = conn.execute(
            "INSERT INTO runs (created_at, git_commit, config_name, strategy, config_json, summary_json) VALUES (?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), git_commit(), config_name, result.strategy,
             json.dumps(config, default=str), json.dumps(summary, default=str)),
        )
        run_id = cur.lastrowid
        conn.executemany("INSERT INTO equity VALUES (?,?,?)",
                         [(run_id, d.date().isoformat(), float(v)) for d, v in result.equity.items()])
        w = result.weights.stack()
        conn.executemany("INSERT INTO weights VALUES (?,?,?,?)",
                         [(run_id, d.date().isoformat(), t, float(v)) for (d, t), v in w.items() if abs(v) > 1e-9])
        conn.executemany("INSERT INTO trades VALUES (?,?,?,?,?,?)",
                         [(run_id, r.date.date().isoformat(), r.ticker, r.units, r.price, r.value) for r in result.trades.itertuples()])
    return run_id
