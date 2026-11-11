"""NSE market clock in IST — sessions, hourly candle boundaries, next tick.

NSE equity trades 09:15–15:30 IST, Monday to Friday. Hourly candles therefore
close at 10:15, 11:15, 12:15, 13:15, 14:15, 15:15 and a final partial bar at
15:30. The simulator wakes just after each of those.

Holidays: NSE closes ~12–15 days a year and there is no free machine-readable
list here, so known dates live in config/market_holidays.yaml. A missed holiday
is harmless in practice — no new candle forms, the feed returns nothing new, and
the tick becomes a no-op — but it is logged so the gap is never silent.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

IST = timezone(timedelta(hours=5, minutes=30))
OPEN = time(9, 15)
CLOSE = time(15, 30)

# Candle boundaries at which the simulator evaluates (end of each hourly bar).
TICKS = [time(10, 15), time(11, 15), time(12, 15), time(13, 15),
         time(14, 15), time(15, 15), time(15, 30)]

_HOLIDAYS: set[date] | None = None


def now_ist() -> datetime:
    return datetime.now(IST)


def load_holidays() -> set[date]:
    global _HOLIDAYS
    if _HOLIDAYS is not None:
        return _HOLIDAYS
    _HOLIDAYS = set()
    try:
        import yaml
        from src.orchestration.config import PROJECT_ROOT
        p = Path(PROJECT_ROOT) / "config" / "market_holidays.yaml"
        if p.is_file():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
            for d in data.get("holidays", []) or []:
                _HOLIDAYS.add(d if isinstance(d, date) else datetime.fromisoformat(str(d)).date())
    except Exception:  # noqa: BLE001 — an unreadable list must not stop trading
        pass
    return _HOLIDAYS


def is_trading_day(d: date | None = None) -> bool:
    d = d or now_ist().date()
    return d.weekday() < 5 and d not in load_holidays()


def is_market_open(ts: datetime | None = None) -> bool:
    ts = ts or now_ist()
    return is_trading_day(ts.date()) and OPEN <= ts.time() <= CLOSE


def session_bounds(d: date) -> tuple[datetime, datetime]:
    return (datetime.combine(d, OPEN, IST), datetime.combine(d, CLOSE, IST))


def next_tick(ts: datetime | None = None) -> datetime:
    """The next candle boundary at which to evaluate. Rolls to the next trading
    day once the session is over."""
    ts = ts or now_ist()
    if is_trading_day(ts.date()):
        for t in TICKS:
            cand = datetime.combine(ts.date(), t, IST)
            if cand > ts:
                return cand
    d = ts.date() + timedelta(days=1)
    for _ in range(10):                      # skip weekends/holidays
        if is_trading_day(d):
            return datetime.combine(d, TICKS[0], IST)
        d += timedelta(days=1)
    return datetime.combine(d, TICKS[0], IST)


def seconds_until(ts: datetime) -> float:
    return max((ts - now_ist()).total_seconds(), 0.0)


def describe(ts: datetime | None = None) -> str:
    ts = ts or now_ist()
    if not is_trading_day(ts.date()):
        why = "holiday" if ts.date() in load_holidays() else "weekend"
        return f"{ts:%Y-%m-%d %H:%M} IST — market closed ({why})"
    if ts.time() < OPEN:
        return f"{ts:%Y-%m-%d %H:%M} IST — pre-open"
    if ts.time() > CLOSE:
        return f"{ts:%Y-%m-%d %H:%M} IST — after close"
    return f"{ts:%Y-%m-%d %H:%M} IST — market OPEN"
