"""
Staging the price store for scheduled runs.

Scheduled tasks run each command as its own process on a Linux shell where the
repo folder is a mount. SQLite fails on that mount ("disk I/O error") while
plain file reads, writes, copies and renames work. So a scheduled run copies
`prices.db` to the shell's own disk first (`stage-in`), every later command
finds that copy through a pointer file next to the real database, and the run
copies it back at the end (`stage-out`). Nothing here opens the real file with
SQLite, and no environment variable is needed, because the pointer is a file.

    python -m core.prices stage-in
    python -m core.prices stage-out

On that mount creating, writing and renaming files works but deleting fails, so
nothing here deletes or truncates anything under the data root. The pointer is a
state record that is rewritten (new file, then rename over it), never removed:
`state` is "in" while a staged copy is waiting to be copied back and "out"
otherwise. Only the shell's own staging directory is cleaned up.

The store runs in journal mode DELETE, so when no write is running the file on
disk is complete and a plain copy is a valid database. A `-journal`, `-wal` or
`-shm` file next to the real database means a write is running (or crashed).
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sqlite3
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core.paths import investor_dir

EXIT_OK, EXIT_FAILED, EXIT_REFUSED = 0, 1, 2
RUN_ASSUMED_FINISHED_AFTER = timedelta(hours=6)
SIDECAR_SUFFIXES = ("-journal", "-wal", "-shm")


def real_db() -> Path:
    return investor_dir("prices.db")


def pointer_path() -> Path:
    return investor_dir("prices.db.staged")


def staging_dir() -> Path:
    return Path(tempfile.gettempdir()) / "finance_hub_prices"


def _sidecars(db: Path) -> list[Path]:
    return [db.with_name(db.name + suffix) for suffix in SIDECAR_SUFFIXES if db.with_name(db.name + suffix).exists()]


def read_pointer() -> dict | None:
    """The pointer record, or None if there is no usable one. A record without `state` (old format) counts as "out"."""
    try:
        record = json.loads(pointer_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict):
        return None
    return {**record, "state": "in" if record.get("state") == "in" else "out"}


@dataclass(frozen=True)
class StagingStatus:
    """Whether a scheduled run (on any machine) has the price store staged, read from the pointer.

    `active`: state "in" and younger than RUN_ASSUMED_FINISHED_AFTER, so the run's copy-back may still come
    and would overwrite prices written to the real file meanwhile. `stale`: state "in" but older than that,
    or with no readable `staged_at` (the age cannot be shown to be young), so the run most likely ended
    without copying back. `since` is the staged_at time (UTC), None when unreadable."""
    active: bool = False
    stale: bool = False
    since: datetime | None = None


def staging_status(now: datetime) -> StagingStatus:
    """The staging state at `now` (timezone-aware, passed in). No pointer or state "out" is neither active nor stale."""
    record = read_pointer()
    if record is None or record["state"] != "in":
        return StagingStatus()
    try:
        since = datetime.fromisoformat(str(record["staged_at"]))
    except (KeyError, ValueError):
        return StagingStatus(stale=True)
    if since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    if now - since < RUN_ASSUMED_FINISHED_AFTER:
        return StagingStatus(active=True, since=since)
    return StagingStatus(stale=True, since=since)


def staged_path() -> Path | None:
    """The staged copy this machine should use, or None (no live pointer, other machine, copy gone, bad file)."""
    record = read_pointer()
    if record is None or record["state"] != "in":
        return None
    try:
        if record["node"] != platform.node():
            return None
        path = Path(record["path"])
    except (KeyError, TypeError):
        return None
    return path if path.is_file() else None


def _write_pointer(state: str, staged: Path | None = None) -> None:
    """Rewrite the pointer through a new uniquely named file and a rename, since the mount cannot delete or truncate."""
    existing = read_pointer() or {}
    fresh_copy = staged is not None
    record = {
        "node": platform.node(),
        "path": str(staged) if fresh_copy else existing.get("path", ""),
        "staged_at": datetime.now(timezone.utc).isoformat(timespec="seconds") if fresh_copy
        else existing.get("staged_at", ""),
        "state": state,
    }
    target = pointer_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    fresh = target.with_name(f"{target.name}.{uuid.uuid4().hex}.tmp")
    fresh.write_text(json.dumps(record), encoding="utf-8")
    os.replace(fresh, target)


def _remove(path: Path) -> None:
    """Only for files in the shell's own staging directory; the mount cannot delete."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def stage_in() -> int:
    real = real_db()
    previous = read_pointer()
    stale_pointer = previous is not None and previous["state"] == "in"
    if previous is not None:
        _write_pointer("out")  # a copy left by a run that never copied back is not trusted

    live = _sidecars(real)
    if live:
        print(f"The app or a price fetch is writing to the price store ({live[0].name} is next to prices.db). "
              "Close the app and any running fetch, then rerun.")
        return EXIT_REFUSED

    staged = staging_dir() / "prices.db"
    staged.parent.mkdir(parents=True, exist_ok=True)
    for leftover in [staged, *_sidecars(staged)]:
        _remove(leftover)
    copied = real.is_file()
    if copied:
        try:
            shutil.copyfile(real, staged)
        except OSError as error:
            print(f"Could not copy the price store to {staged}: {error}")
            return EXIT_FAILED
        if staged.stat().st_size != real.stat().st_size:
            print(f"The copy at {staged} is not the same size as prices.db; nothing was staged.")
            _remove(staged)
            return EXIT_FAILED
    else:
        staged.touch()  # an empty file is an empty database, and the pointer needs a file to point at

    _write_pointer("in", staged)

    what = "copied prices.db" if copied else "no prices.db yet, starting an empty store"
    note = " A staged copy from an earlier run that was never copied back was dropped." if stale_pointer else ""
    print(f"Price store staged at {staged} ({what}).{note}")
    return EXIT_OK


def _staged_is_sound(staged: Path) -> bool:
    # Opening the copy lets SQLite roll back a journal a crashed write left behind.
    try:
        conn = sqlite3.connect(staged)
        try:
            return conn.execute("PRAGMA quick_check").fetchone()[0] == "ok"
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def stage_out() -> int:
    record = read_pointer()
    if record is None or record["state"] != "in":
        print("No staged price store, so nothing to copy back.")
        return EXIT_OK

    staged = staged_path()
    if staged is None:
        print("The staged-copy pointer does not match this machine or its copy is gone; nothing was copied back. "
              "The pointer was kept.")
        return EXIT_REFUSED

    real = real_db()
    live = _sidecars(real)
    if live:
        print(f"Not copied back: {live[0].name} appeared next to prices.db, so the app or a fetch is writing. "
              f"The staged copy is kept at {staged}.")
        return EXIT_REFUSED

    if not _staged_is_sound(staged):
        print(f"Not copied back: the staged copy at {staged} failed its integrity check. "
              "It is kept there; prices.db was not touched.")
        return EXIT_REFUSED

    incoming = real.with_name(f"prices.db.incoming.{uuid.uuid4().hex}")
    try:
        real.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged, incoming)
        os.replace(incoming, real)
    except OSError as error:
        left = f" {incoming.name} was left next to prices.db; it can be deleted on the laptop." if incoming.exists() else ""
        print(f"Could not copy the staged price store back: {error}. The staged copy is kept at {staged}.{left}")
        return EXIT_FAILED

    try:
        _write_pointer("out")
    except OSError as error:
        print(f"Price store copied back to prices.db from {staged}, but the pointer could not be marked as copied "
              f"back: {error}. The next stage-in will report a staged copy that was never copied back; prices.db is current.")
        return EXIT_FAILED
    print(f"Price store copied back to prices.db from {staged}.")
    return EXIT_OK
