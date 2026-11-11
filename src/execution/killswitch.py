"""Phase 7 — kill switch.

A single KILL file (or CLI command) blocks every order path. Checked by the
approval gate AND by the broker clients, so there is no way around it.
"""

from __future__ import annotations

from src.orchestration.config import PROJECT_ROOT

KILL_FILE = PROJECT_ROOT / "KILL"


def is_active() -> bool:
    return KILL_FILE.exists()


def engage(reason: str = "manual") -> None:
    KILL_FILE.write_text(f"KILLED: {reason}\n", encoding="utf-8")


def release() -> None:
    KILL_FILE.unlink(missing_ok=True)


def assert_clear() -> None:
    if is_active():
        raise RuntimeError(
            f"KILL SWITCH ACTIVE ({KILL_FILE}). All order paths are blocked. "
            "Delete the file or run `killswitch release` to re-enable.")
