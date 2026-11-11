"""Price feed for the paper simulator.

Two sources behind one interface:

    LiveFeed    the most recent 1-hour candle per symbol from IIFL. This is the
                real thing, and it needs a valid IIFL session token — which
                expires every day. The feed says so loudly rather than silently
                serving yesterday's prices.

    ReplayFeed  steps through historical 1-hour candles as if they were arriving
                live. Lets the whole simulator be exercised at 6pm on a Thursday
                instead of only during market hours.

Both return {symbol: bar} where bar has open/high/low/close/volume/timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pandas as pd


@dataclass
class Bar:
    symbol: str
    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float


class FeedError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
#  Live — IIFL
# --------------------------------------------------------------------------- #

class LiveFeed:
    name = "live"

    def __init__(self, lookback_days: int = 5):
        from iifl_fetch_ohlcv import (APP_KEY, APP_SECRET, REDIRECT_URL,
                                      IIFLClient)
        self.lookback_days = lookback_days
        self._client = IIFLClient(APP_KEY, APP_SECRET, REDIRECT_URL)
        token = self._client._load_cached_token()
        if not token:
            raise FeedError(
                "No valid IIFL session for today. The token expires daily.\n"
                "  Refresh it (browser + OTP), then restart:\n"
                "    python iifl_fetch_ohlcv.py --symbol RELIANCE --login")
        self._client.token = token
        self._ids: dict[str, str] = {}

    def _instrument_id(self, symbol: str) -> str | None:
        if symbol not in self._ids:
            try:
                self._ids[symbol] = self._client.find_instrument_id(symbol, "NSEEQ")
            except Exception:  # noqa: BLE001 — a bad symbol must not stop the tick
                self._ids[symbol] = None
        return self._ids[symbol]

    def latest(self, symbols: list[str]) -> dict[str, Bar]:
        from iifl_fetch_ohlcv import fetch_ohlcv
        out: dict[str, Bar] = {}
        to_d = date.today()
        from_d = to_d - timedelta(days=self.lookback_days)
        for s in symbols:
            iid = self._instrument_id(s)
            if not iid:
                continue
            try:
                df = fetch_ohlcv(self._client, iid, "NSEEQ", "60 minutes",
                                 from_d, to_d, sleep=0)
            except Exception:  # noqa: BLE001
                continue
            if df is None or not len(df):
                continue
            r = df.iloc[-1]
            out[s] = Bar(s, pd.Timestamp(r["datetime"]), float(r["open"]),
                         float(r["high"]), float(r["low"]), float(r["close"]),
                         float(r.get("volume", 0)))
        if not out:
            raise FeedError("IIFL returned no bars for any requested symbol.")
        return out


# --------------------------------------------------------------------------- #
#  Replay — historical bars played back as if live
# --------------------------------------------------------------------------- #

class ReplayFeed:
    name = "replay"

    # NSE trades 09:15-15:30. IIFL labels an hourly candle by its START, so a
    # session's bars are stamped 09:15, 10:15 ... 15:15. Anything outside that
    # set is not a tradable session bar — a 250-day replay stepped over a bar
    # stamped 08:15, meaning it evaluated the book and could have filled an
    # order before the market opened.
    SESSION_STAMPS = ("09:15", "10:15", "11:15", "12:15", "13:15", "14:15", "15:15")

    def __init__(self, bars: pd.DataFrame, strict_session: bool = True):
        """bars: symbol, datetime, open, high, low, close, volume."""
        if bars.empty:
            raise FeedError("replay feed built from an empty frame")
        bars = bars.copy()
        bars["datetime"] = pd.to_datetime(bars["datetime"])
        if strict_session:
            hhmm = bars["datetime"].dt.strftime("%H:%M")
            keep = hhmm.isin(self.SESSION_STAMPS)
            dropped = int((~keep).sum())
            if dropped:
                odd = sorted(hhmm[~keep].unique())
                print(f"[replay] dropped {dropped} bars stamped outside NSE "
                      f"session boundaries: {odd[:8]}")
            bars = bars[keep]
            if bars.empty:
                raise FeedError("no bars left after session filtering")
        self.bars = bars.sort_values("datetime").reset_index(drop=True)
        self.stamps = list(pd.to_datetime(self.bars["datetime"]).unique())
        self._i = 0

    @classmethod
    def from_iifl(cls, symbols: list[str], days: int = 10) -> "ReplayFeed":
        """Download recent hourly candles once, then replay them offline."""
        from iifl_fetch_ohlcv import (APP_KEY, APP_SECRET, REDIRECT_URL,
                                      IIFLClient, fetch_ohlcv)
        client = IIFLClient(APP_KEY, APP_SECRET, REDIRECT_URL)
        token = client._load_cached_token()
        if not token:
            raise FeedError("replay download needs a valid IIFL token today")
        client.token = token
        to_d, from_d = date.today(), date.today() - timedelta(days=days)
        frames = []
        for s in symbols:
            try:
                iid = client.find_instrument_id(s, "NSEEQ")
                df = fetch_ohlcv(client, iid, "NSEEQ", "60 minutes", from_d, to_d, sleep=0)
            except Exception:  # noqa: BLE001
                continue
            if df is not None and len(df):
                df = df.copy()
                df["symbol"] = s
                frames.append(df)
        if not frames:
            raise FeedError("no hourly candles downloaded for replay")
        return cls(pd.concat(frames, ignore_index=True))

    @property
    def exhausted(self) -> bool:
        return self._i >= len(self.stamps)

    def current_time(self) -> pd.Timestamp | None:
        return None if self.exhausted else pd.Timestamp(self.stamps[self._i])

    def latest(self, symbols: list[str]) -> dict[str, Bar]:
        """Bars for the current replay timestamp, then advance the clock."""
        if self.exhausted:
            return {}
        ts = self.stamps[self._i]
        self._i += 1
        chunk = self.bars[(self.bars["datetime"] == ts) &
                          (self.bars["symbol"].isin(symbols))]
        return {r["symbol"]: Bar(r["symbol"], pd.Timestamp(r["datetime"]),
                                 float(r["open"]), float(r["high"]), float(r["low"]),
                                 float(r["close"]), float(r.get("volume", 0)))
                for _, r in chunk.iterrows()}

    def all_symbols(self) -> list[str]:
        return sorted(self.bars["symbol"].unique())
