import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    return Path(os.environ.get("FINANCE_HUB_DATA", REPO_ROOT / "data")).resolve()


def handoff_dir() -> Path:
    return data_root() / "handoff"


def investor_dir(*parts: str) -> Path:
    return data_root().joinpath("investor", *parts)


def local_app_dir() -> Path | None:
    """Windows' per-user app folder for finance_hub, or None where LOCALAPPDATA isn't set."""
    base = os.environ.get("LOCALAPPDATA", "")
    return Path(base) / "finance_hub" if base else None
