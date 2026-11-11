"""Phase 7 — the approval gate. THE most important safety code in the project.

Design (spec §542), architecturally enforced rather than merely documented:

  1. `rebalance` writes data/reports/orders_YYYY-MM-DD.csv + a human-readable
     HTML brief, and prints an approval TOKEN.
  2. The token is a SHA-256 hash of the order file's contents — so if you edit or
     delete rows (which you are encouraged to do), the old token stops matching
     and a fresh review is required.
  3. `execute --file ... --token ...` additionally demands an interactively typed
     confirmation phrase.
  4. Only then does anything reach a broker.

`require_interactive()` raises unless a real TTY is attached, which is what makes
"no scheduler can ever transmit an order" true in code, not just in prose.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

CONFIRM_PHRASE = "I APPROVE THESE ORDERS"


def order_token(order_file: Path) -> str:
    """SHA-256 of the order file contents (first 16 hex chars)."""
    return hashlib.sha256(Path(order_file).read_bytes()).hexdigest()[:16]


def verify_token(order_file: Path, token: str) -> bool:
    return bool(token) and order_token(order_file) == token


def require_interactive() -> None:
    """Refuse to proceed unless a human is genuinely at a terminal.

    This is the structural guarantee that a scheduled job (Task Scheduler, cron,
    CI, a background `nohup`) can never place an order: those have no TTY.
    """
    if not (sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()):
        raise RuntimeError(
            "REFUSED: `execute` requires an interactive terminal. No scheduled or "
            "background process may transmit orders. Run it yourself, by hand.")


def confirm_phrase(expected: str = CONFIRM_PHRASE) -> bool:
    require_interactive()
    print(f'\nType exactly:  {expected}')
    try:
        typed = input("> ").strip()
    except EOFError:
        return False
    return typed == expected


def approve(order_file: Path, token: str) -> None:
    """Full gate: interactive + token match + typed phrase. Raises on failure."""
    require_interactive()
    if not verify_token(order_file, token):
        raise RuntimeError(
            "TOKEN MISMATCH — the order file does not match the token you supplied.\n"
            "If you edited the file (good), re-run `rebalance` to get a fresh token, "
            "or recompute it and re-read the brief before approving.")
    if not confirm_phrase():
        raise RuntimeError("Confirmation phrase not matched — nothing was sent.")
