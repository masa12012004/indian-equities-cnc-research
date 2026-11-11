"""Persistent paper-trading account — JSON state, CSV ledgers.

Files under data/paper/<namespace>/:
    account.json      cash, open positions, running totals — the source of truth
    trades.csv        one row per fill (BUY/SELL) with every cost itemised
    equity.csv        mark-to-market equity at every tick
    daily.csv         one row per session: open, close, P&L, costs

TWO NAMESPACES, DELIBERATELY SEPARATE
-------------------------------------
    live    data/paper/          the real running simulation
    replay  data/paper/replay/   historical playback, a throwaway sandbox

A replay stamps its fills with the *bar's* timestamp, so a 10-day replay writes
trades dated 10 days ago. If those land in the live ledger the live account
inherits positions it never opened, on dates it was never running. Keeping the
two in separate directories is what makes the live ledger mean what it says.

Because the account is written to disk after every tick, tomorrow's starting
capital IS whatever today left behind — restarting the process, or a crash,
resumes exactly where it stopped. That is the whole point of persisting rather
than holding state in memory.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.orchestration.config import PROJECT_ROOT

PAPER_ROOT = PROJECT_ROOT / "data" / "paper"

LIVE = "live"
REPLAY = "replay"

# Which namespace the process is operating on. Set once, at the top of a runner.
_NAMESPACE = LIVE


def set_namespace(name: str) -> None:
    """Point every path in this module at `live` or `replay`."""
    global _NAMESPACE
    if name not in (LIVE, REPLAY):
        raise ValueError(f"unknown paper namespace {name!r}")
    _NAMESPACE = name


def namespace() -> str:
    return _NAMESPACE


def paper_dir(ns: str | None = None) -> Path:
    """live -> data/paper ; replay -> data/paper/replay."""
    ns = ns or _NAMESPACE
    return PAPER_ROOT if ns == LIVE else PAPER_ROOT / ns


# Path accessors. These are functions, not constants, because the namespace is
# chosen at runtime — a module-level constant would freeze the wrong directory
# at import time.

def account_path(ns: str | None = None) -> Path:
    return paper_dir(ns) / "account.json"


def trades_path(ns: str | None = None) -> Path:
    return paper_dir(ns) / "trades.csv"


def equity_path(ns: str | None = None) -> Path:
    return paper_dir(ns) / "equity.csv"


def daily_path(ns: str | None = None) -> Path:
    return paper_dir(ns) / "daily.csv"


TRADE_COLUMNS = [
    "timestamp", "session_date", "mode", "symbol", "side", "shares", "price",
    "gross_value", "brokerage", "stt", "exchange_txn", "sebi_fee", "stamp_duty",
    "gst", "dp_charge", "slippage", "total_cost", "net_cash_flow",
    "realised_pnl", "reason", "cash_after", "equity_after",
]
EQUITY_COLUMNS = ["timestamp", "session_date", "mode", "cash", "positions_value",
                  "equity", "open_positions", "day_pnl", "total_costs"]
DAILY_COLUMNS = ["session_date", "mode", "open_equity", "close_equity", "day_pnl",
                 "day_pnl_pct", "trades", "costs", "open_positions"]


@dataclass
class Position:
    symbol: str
    shares: int
    entry_price: float
    entry_time: str
    stop_price: float
    target_price: float
    cost_paid: float = 0.0          # entry costs, for true P&L on exit
    last_price: float = 0.0         # most recent mark; 0 = never marked
    last_price_time: str = ""
    # Liquidity profile captured AT ENTRY, so the exit is charged the same
    # slippage the entry was rather than silently reverting to the 10bps floor.
    amihud: float | None = None
    vol: float | None = None

    def mark(self, price: float, when: str) -> None:
        if price and price > 0:
            self.last_price = float(price)
            self.last_price_time = when

    @property
    def price_now(self) -> float:
        """Last known mark, falling back to entry only if never marked."""
        return self.last_price if self.last_price > 0 else self.entry_price

    def market_value(self, price: float | None = None) -> float:
        return self.shares * (price if price and price > 0 else self.price_now)

    def unrealised(self, price: float | None = None) -> float:
        px = price if price and price > 0 else self.price_now
        return self.shares * (px - self.entry_price)


@dataclass
class Account:
    starting_capital: float = 100_000.0
    cash: float = 100_000.0
    positions: dict[str, Position] = field(default_factory=dict)
    realised_pnl: float = 0.0
    total_costs: float = 0.0
    n_trades: int = 0
    session_date: str = ""
    day_open_equity: float = 100_000.0
    day_open_trades: int = 0          # snapshot so daily.csv reports PER-DAY,
    day_open_costs: float = 0.0       # not running totals
    last_tick: str = ""
    target_book: list = field(default_factory=list)   # today's ranked candidates
    book_date: str = ""
    rotate_date: str = ""             # last session the book was ACTED on
    mode: str = LIVE                  # which namespace produced this account

    # ---------- valuation ----------

    def positions_value(self, prices: dict[str, float] | None = None) -> float:
        prices = prices or {}
        return sum(p.market_value(prices.get(s)) for s, p in self.positions.items())

    def equity(self, prices: dict[str, float] | None = None) -> float:
        return self.cash + self.positions_value(prices)

    def unrealised_pnl(self, prices: dict[str, float] | None = None) -> float:
        prices = prices or {}
        return sum(p.unrealised(prices.get(s)) for s, p in self.positions.items())

    def mark_all(self, prices: dict[str, float], when: str) -> None:
        for s, p in self.positions.items():
            if s in prices:
                p.mark(prices[s], when)

    def price_map(self) -> dict[str, float]:
        """Last known price for every open position — never entry_price unless
        the position has genuinely never been marked."""
        return {s: p.price_now for s, p in self.positions.items()}

    # ---------- persistence ----------

    def to_dict(self) -> dict:
        d = asdict(self)
        d["positions"] = {s: asdict(p) for s, p in self.positions.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Account":
        raw = dict(d)
        pos = {}
        for s, p in (raw.pop("positions", {}) or {}).items():
            pos[s] = Position(**{k: v for k, v in p.items()
                                 if k in Position.__dataclass_fields__})
        acc = cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})
        acc.positions = pos
        return acc

    def save(self, ns: str | None = None) -> None:
        path = account_path(ns)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        tmp.replace(path)             # atomic: a crash mid-write cannot corrupt

    @classmethod
    def load(cls, starting_capital: float = 100_000.0,
             ns: str | None = None) -> "Account":
        path = account_path(ns)
        if path.is_file():
            try:
                acc = cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
                if not acc.mode:
                    acc.mode = ns or _NAMESPACE
                return acc
            except (ValueError, TypeError) as e:
                print(f"[state] {path.name} unreadable ({e}); starting fresh")
        return cls(starting_capital=starting_capital, cash=starting_capital,
                   day_open_equity=starting_capital, mode=ns or _NAMESPACE)


# --------------------------------------------------------------------------- #
#  Ledgers
# --------------------------------------------------------------------------- #

def _append(path: Path, columns: list[str], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    row = {**row, "mode": row.get("mode") or _NAMESPACE}
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def log_trade(row: dict) -> None:
    _append(trades_path(), TRADE_COLUMNS, row)


def log_equity(row: dict) -> None:
    _append(equity_path(), EQUITY_COLUMNS, row)


def log_daily(row: dict) -> None:
    _append(daily_path(), DAILY_COLUMNS, row)


def last_daily_row(ns: str | None = None) -> dict | None:
    """The most recent completed session from daily.csv, or None."""
    path = daily_path(ns)
    if not path.is_file():
        return None
    try:
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return rows[-1] if rows else None
    except OSError:
        return None


def reset(starting_capital: float = 100_000.0, ns: str | None = None) -> Account:
    """Wipe the account and ledgers in ONE namespace — a fresh simulation."""
    ns = ns or _NAMESPACE
    paper_dir(ns).mkdir(parents=True, exist_ok=True)
    for p in (account_path(ns), trades_path(ns), equity_path(ns), daily_path(ns)):
        p.unlink(missing_ok=True)
    acc = Account(starting_capital=starting_capital, cash=starting_capital,
                  day_open_equity=starting_capital, mode=ns)
    acc.save(ns)
    return acc


# --------------------------------------------------------------------------- #
#  Back-compat shims
# --------------------------------------------------------------------------- #
# Older call sites imported these as module constants. They resolve to the LIVE
# namespace, which is what every one of those call sites meant.

PAPER_DIR = PAPER_ROOT
ACCOUNT = account_path(LIVE)
TRADES = trades_path(LIVE)
EQUITY = equity_path(LIVE)
DAILY = daily_path(LIVE)
