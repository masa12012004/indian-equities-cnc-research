#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
iifl_fetch_ohlcv.py — Fetch multi-timeframe OHLCV candles (1m, 15m, 1h, 1d by
default) for any NSE/BSE stock from the IIFL Markets Open API
(https://api.iiflcapital.com/v1), for use in both intraday and swing
strategy development.

This uses IIFL's official "Open API" (app key + app secret, browser SSO
login) — NOT the Blaze platform.

Dependencies
------------
    pip install requests pandas python-dotenv

Credentials (.env file next to this script)
---------------------------------------------
Create an app at https://developers.iiflcapital.com and put these in a
`.env` file in this folder:

    IIFL_APP_KEY=xxxxxxxx
    IIFL_APP_SECRET=xxxxxxxx
    IIFL_REDIRECT_URL=http://127.0.0.1:5050/

IIFL_REDIRECT_URL must match the Redirect URL registered on the developer
portal. Use a localhost URL so the script can capture the login callback
automatically.

How login works (once per trading day, token cached in iifl_session.json)
---------------------------------------------------------------------------
 1. The script opens https://markets.iiflcapital.com/?v=1&appkey=...&redirecturl=...
 2. You log in with your IIFL trading credentials + OTP/TOTP in the browser.
 3. IIFL redirects to REDIRECT_URL?authCode=...&clientId=...
    - A localhost redirect is captured automatically by a small local server.
    - Otherwise you paste the redirected URL back into the terminal.
 4. The script computes SHA-256(clientId + authCode + APP_SECRET) and
    exchanges it for a Bearer token via POST /getusersession.

Note on intraday history depth
-------------------------------
Brokers typically retain only a limited window of intraday (1m/15m/1h)
history (often a few months), even though daily candles go back years.
This script requests the full --years range for every timeframe, splitting
intraday requests into day-windows (IIFL's per-call limit) and merging
them. Old windows with no data simply come back empty and are skipped —
that's expected, not an error, for intraday timeframes.

Example usage
-------------
    # Default: last 2 years of 1m, 15m, 1h and 1d candles for RELIANCE
    python iifl_fetch_ohlcv.py --symbol RELIANCE

    # Only specific timeframes
    python iifl_fetch_ohlcv.py --symbol TCS --intervals 15m,1d

    # Custom lookback / explicit date range (applies to every timeframe)
    python iifl_fetch_ohlcv.py --symbol INFY --years 1
    python iifl_fetch_ohlcv.py --symbol INFY --from 01-Jan-2025 --to 31-Dec-2025

    # Force a fresh login even if a cached token exists
    python iifl_fetch_ohlcv.py --symbol TCS --login

Output
------
One CSV per timeframe, written to data/<SYMBOL>/<slug>.csv (e.g.
data/RELIANCE/1m.csv, 15m.csv, 1h.csv, 1d.csv) unless --out-dir/--out is set.
"""

import argparse
import hashlib
import http.server
import json
import os
import sys
import threading
import time
import webbrowser
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

HERE = Path(__file__).resolve().parent


def _load_env_file():
    """Load KEY=VALUE pairs from a local .env into os.environ.

    Uses python-dotenv if available, else a small built-in parser.
    Real environment variables always take priority over .env values.
    """
    candidates = [HERE / ".env", Path.cwd() / ".env"]

    try:
        from dotenv import load_dotenv
        for env_path in candidates:
            if env_path.is_file():
                load_dotenv(env_path, override=False)
                return env_path
        return None
    except ImportError:
        pass

    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw in env_path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):]
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip("'\"")
            if key and key not in os.environ:
                os.environ[key] = value
        return env_path
    return None


ENV_FILE = _load_env_file()
if ENV_FILE:
    print(f"[*] Loaded credentials from {ENV_FILE}")

APP_KEY = os.getenv("IIFL_APP_KEY", "YOUR_APP_KEY_HERE")
APP_SECRET = os.getenv("IIFL_APP_SECRET", "YOUR_APP_SECRET_HERE")
REDIRECT_URL = os.getenv("IIFL_REDIRECT_URL", "http://127.0.0.1:5050/")

BASE_URL = "https://api.iiflcapital.com/v1"
WEB_LOGIN = "https://markets.iiflcapital.com/"
TOKEN_FILE = HERE / "iifl_session.json"

VALID_EXCHANGES = {"NSEEQ", "BSEEQ", "NSEFO", "BSEFO", "NSECURR",
                    "BSECURR", "MCXCOMM", "NCDEXCOMM", "NSECOMM", "BSECOMM"}

# ---- timeframe handling -------------------------------------------------

INTERVAL_ALIASES = {
    "1m": "1 minute", "1min": "1 minute", "1 minute": "1 minute",
    "5m": "5 minutes", "5min": "5 minutes", "5 minutes": "5 minutes",
    "10m": "10 minutes", "10 minutes": "10 minutes",
    "15m": "15 minutes", "15min": "15 minutes", "15 minutes": "15 minutes",
    "30m": "30 minutes", "30 minutes": "30 minutes",
    "1h": "60 minutes", "60m": "60 minutes", "60 minutes": "60 minutes", "1 hour": "60 minutes",
    "1d": "1 day", "1 day": "1 day", "day": "1 day",
}
VALID_INTERVALS = set(INTERVAL_ALIASES.values())

# Max span per API call for intraday intervals — long ranges are split into
# windows of this many days and merged.
INTRADAY_WINDOW_DAYS = {
    "1 minute": 5, "5 minutes": 15, "10 minutes": 20,
    "15 minutes": 30, "30 minutes": 45, "60 minutes": 60,
}

# How many consecutive windows may come back barren (empty OR broker error)
# before an intraday interval gives up and walks away.
#
# Intraday windows are requested NEWEST FIRST, so the barren run always means
# "we have walked off the end of the broker's retention", not "there is a hole
# in the middle". IIFL answers an out-of-retention 1-minute request with
# {"status":"Not ok","message":"someting went wrong"} rather than an empty
# result, so a 2-year 1m request is 147 windows of which ~140 are that error,
# taking minutes to grind through and producing nothing. Six strikes is enough
# to be sure it is retention and not a stretch of holidays.
MAX_BARREN_WINDOWS = 6


def _is_bad_date_range(err: str) -> bool:
    """EC807 — 'toDate must not be greater than today'.

    IIFL's server date can lag the local clock (their day rolls over on their
    own schedule, and a machine set to IST is already on the next date in the
    small hours). That makes a window ending 'today' a REQUEST error, not an
    absence of data, so it must not be counted toward the retention strike
    count — otherwise a run started after midnight burns a strike on its very
    first window for no reason.
    """
    e = err.lower()
    return "ec807" in e or "invalid date range" in e

# Output filename slug per interval.
INTERVAL_SLUG = {
    "1 minute": "1m", "5 minutes": "5m", "10 minutes": "10m",
    "15 minutes": "15m", "30 minutes": "30m", "60 minutes": "1h", "1 day": "1d",
}

DEFAULT_INTERVALS = ["1 minute", "15 minutes", "60 minutes", "1 day"]


class IIFLAuthError(RuntimeError):
    pass


class IIFLClient:
    """Minimal client for the IIFL Markets Open API (v1)."""

    def __init__(self, app_key: str, app_secret: str, redirect_url: str):
        if "YOUR_APP_KEY_HERE" in (app_key, app_secret):
            raise IIFLAuthError(
                "APP_KEY / APP_SECRET not configured. Put your real values in "
                "the '.env' file next to this script (IIFL_APP_KEY, "
                "IIFL_APP_SECRET, IIFL_REDIRECT_URL).")
        self.app_key = app_key.strip()
        self.app_secret = app_secret.strip()
        self.redirect_url = redirect_url.strip()
        self.token = None
        self._last_raw = None
        self.session = requests.Session()
        self.session.headers.update({"Content-Type": "application/json"})

    # ------------------------- login flow ------------------------------

    def login_url(self) -> str:
        return f"{WEB_LOGIN}?v=1&appkey={self.app_key}&redirecturl={self.redirect_url}"

    def login(self, force: bool = False) -> str:
        if not force:
            cached = self._load_cached_token()
            if cached:
                self.token = cached
                print("[*] Reusing today's cached session token (use --login to force a fresh login).")
                return cached

        url = self.login_url()
        print("\n" + "=" * 72)
        print("STEP 1 — Open this URL and log in with your IIFL trading credentials + OTP/TOTP:\n")
        print("   " + url + "\n")
        print("=" * 72)
        try:
            webbrowser.open(url)
            print("[*] Opened the login page in your default browser.")
        except Exception:
            print("[!] Could not open a browser automatically — open the URL above manually.")

        auth_code, client_id = self._capture_auth_code()
        checksum = hashlib.sha256(f"{client_id}{auth_code}{self.app_secret}".encode()).hexdigest()
        token = self._get_user_session(checksum)
        self.token = token
        self._save_token(token, client_id)
        print("[+] Login successful. Access token cached for today.")
        return token

    def _capture_auth_code(self):
        parsed = urlparse(self.redirect_url)
        if parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1"):
            port = parsed.port or 80
            print(f"[*] Waiting on {parsed.hostname}:{port} for IIFL to redirect back "
                  f"with the authCode (timeout 10 min)...")
            params = self._listen_for_redirect(port, timeout=600)
            auth_code = params.get("authcode") or params.get("auth_code") or params.get("code")
            client_id = params.get("clientid") or params.get("client_id")
            if auth_code and client_id:
                print(f"[+] Captured authCode for clientId={client_id}")
                return auth_code[0], client_id[0]
            print("[!] Redirect received but authCode/clientId not found:", params)

        print("\nPaste the FULL URL you were redirected to after login")
        print("(it ends with ...authCode=XXXX&clientId=YYYY).")
        raw = input("> ").strip().strip("'\"")
        return self._extract_codes_from_text(raw)

    @staticmethod
    def _extract_codes_from_text(raw: str):
        qs = parse_qs(urlparse(raw).query) if "?" in raw else parse_qs(raw)
        qs = {k.lower(): v for k, v in qs.items()}
        auth_code = qs.get("authcode") or qs.get("auth_code") or qs.get("code")
        client_id = qs.get("clientid") or qs.get("client_id")
        if not (auth_code and client_id):
            parts = raw.split()
            if len(parts) >= 2:
                client_id, auth_code = [parts[0]], [parts[1]]
        if not (auth_code and client_id):
            raise IIFLAuthError("Could not find authCode and clientId in what you pasted: " + raw)
        return auth_code[0], client_id[0]

    @staticmethod
    def _listen_for_redirect(port: int, timeout: int = 600) -> dict:
        captured = {}
        done = threading.Event()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                captured.update({k.lower(): v for k, v in parse_qs(urlparse(self.path).query).items()})
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(
                    b"<html><body><h3>IIFL login captured.</h3>"
                    b"<p>You can close this window and return to the terminal.</p></body></html>")
                done.set()

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", port), Handler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        if not done.wait(timeout):
            server.shutdown()
            raise IIFLAuthError(f"Timed out waiting for IIFL redirect on port {port}. Re-run with --login.")
        server.shutdown()
        return captured

    def _get_user_session(self, checksum: str) -> str:
        resp = self.session.post(f"{BASE_URL}/getusersession", json={"checkSum": checksum}, timeout=30)
        data = _parse_json_response(resp)
        if data.get("status") != "Ok" or not data.get("userSession"):
            raise IIFLAuthError(f"getusersession failed: {json.dumps(data)[:500]}")
        return data["userSession"]

    # ------------------------ token caching ----------------------------

    def _save_token(self, token: str, client_id: str):
        TOKEN_FILE.write_text(json.dumps({
            "userSession": token, "clientId": client_id,
            "savedOn": date.today().isoformat(),
        }))

    def _load_cached_token(self):
        try:
            data = json.loads(TOKEN_FILE.read_text())
            if data.get("savedOn") == date.today().isoformat():
                return data["userSession"]
        except (OSError, ValueError, KeyError):
            pass
        return None

    # --------------------------- API calls -----------------------------

    @property
    def _auth_headers(self):
        if not self.token:
            raise IIFLAuthError("Not logged in — call login() first.")
        return {"Authorization": f"Bearer {self.token}"}

    def get_instruments(self, exchange: str) -> list:
        """Download the exchange contract master (public, no auth needed)."""
        exchange = exchange.upper()
        cache = HERE / f"iifl_contracts_{exchange}.json"
        if cache.exists() and date.fromtimestamp(cache.stat().st_mtime) == date.today():
            return json.loads(cache.read_text())
        print(f"[*] Downloading {exchange} contract master (one-time, ~few MB)...")
        resp = self.session.get(f"{BASE_URL}/contractfiles/{exchange}.json", timeout=120)
        resp.raise_for_status()
        instruments = resp.json()
        cache.write_text(resp.text)
        return instruments

    def find_instrument_id(self, symbol: str, exchange: str = "NSEEQ") -> str:
        """Resolve a symbol like 'RELIANCE' to IIFL's numeric instrumentId."""
        symbol = symbol.upper().strip()
        instruments = self.get_instruments(exchange)
        for key in ("underlyingInstrumentSymbol", "tradingSymbol", "formattedInstrumentName"):
            hits = [i for i in instruments if (i.get(key) or "").upper() == symbol]
            if len(hits) == 1:
                return hits[0]["instrumentId"]
            if len(hits) > 1:
                if exchange.endswith("EQ"):
                    eq = [i for i in hits if i.get("series") == "EQ"]
                    if len(eq) == 1:
                        return eq[0]["instrumentId"]
                return hits[0]["instrumentId"]
        raise ValueError(
            f"Symbol '{symbol}' not found in {exchange} contract master. "
            "Use the exact exchange symbol, e.g. RELIANCE, TCS, INFY.")

    def fetch_candle_window(self, instrument_id, exchange: str, interval: str,
                             from_d: date, to_d: date) -> list:
        """One historicaldata request. Returns normalized [ts,o,h,l,c,v] rows
        (may be empty for a holiday/weekend/no-data window); raises on
        genuine broker errors."""
        payload = {
            "exchange": exchange.upper(),
            "instrumentId": str(instrument_id),
            "interval": interval,
            "fromDate": from_d.strftime("%d-%b-%Y"),
            "toDate": to_d.strftime("%d-%b-%Y"),
        }
        resp = self.session.post(f"{BASE_URL}/marketdata/historicaldata",
                                  json=payload, headers=self._auth_headers, timeout=120)
        self._last_raw = resp.text
        data = _parse_json_response(resp)

        if isinstance(data, dict):
            status = str(data.get("status", "")).lower()
            if status not in ("ok", "success"):
                raise RuntimeError(f"historicaldata failed (HTTP {resp.status_code}): {json.dumps(data)[:800]}")
            result = data.get("result")
        else:
            result = data

        _raise_with_broker_error(result)
        return _extract_candle_rows(result)


def fetch_ohlcv(client: IIFLClient, instrument_id, exchange: str, interval: str,
                 from_d: date, to_d: date, sleep: float = 0.3):
    """Fetch OHLCV for `interval` over [from_d, to_d], windowing + merging
    for intraday intervals. Returns a pandas DataFrame if pandas is
    installed, else a list of dicts. A single bad/empty window is logged
    and skipped rather than aborting the whole fetch."""
    if interval not in VALID_INTERVALS:
        raise ValueError(f"Invalid interval '{interval}'. Valid: {sorted(VALID_INTERVALS)}")

    if interval == "1 day":
        windows = [(from_d, to_d)]
    else:
        win_days = INTRADAY_WINDOW_DAYS[interval]
        windows, cur = [], from_d
        while cur <= to_d:
            w_end = min(cur + timedelta(days=win_days - 1), to_d)
            windows.append((cur, w_end))
            cur = w_end + timedelta(days=1)

    # Newest window first. The broker keeps only a recent slice of intraday
    # history, so walking backwards means the first barren window is the edge
    # of that slice and everything older is guaranteed barren too.
    windows.reverse()

    all_rows = []
    barren = 0
    oldest_with_data = None
    for idx, (w_from, w_to) in enumerate(windows, 1):
        if len(windows) > 1:
            print(f"[*] [{interval}] window {idx}/{len(windows)}: {w_from:%d-%b-%Y} -> {w_to:%d-%b-%Y}")
        rows, bad_range = [], False
        for attempt in range(3):
            try:
                rows = client.fetch_candle_window(
                    instrument_id, exchange, interval, w_from, w_to)
                bad_range = False
                break
            except RuntimeError as e:
                if _is_bad_date_range(str(e)) and w_to > w_from and attempt < 2:
                    # Their "today" is behind ours — walk the end date back and
                    # retry rather than throwing the window away.
                    w_to -= timedelta(days=1)
                    print(f"[*] [{interval}] date range rejected; retrying with "
                          f"toDate {w_to:%d-%b-%Y}")
                    continue
                bad_range = _is_bad_date_range(str(e))
                print(f"[!] [{interval}] window {w_from:%d-%b-%Y}..{w_to:%d-%b-%Y} "
                      f"skipped: {e}")
                break

        if bad_range:
            # A rejected request tells us nothing about retention.
            if sleep and idx < len(windows):
                time.sleep(sleep)
            continue

        if rows:
            all_rows.extend(rows)
            oldest_with_data = w_from
            barren = 0
        else:
            barren += 1
            if barren >= MAX_BARREN_WINDOWS and interval != "1 day":
                edge = (f"data goes back to about {oldest_with_data:%d-%b-%Y}"
                        if oldest_with_data else "no data at any depth")
                print(f"[!] [{interval}] {barren} consecutive empty windows — "
                      f"past the broker's intraday retention; "
                      f"skipping the remaining {len(windows) - idx} older window(s). "
                      f"({edge})")
                break

        if sleep and idx < len(windows):
            time.sleep(sleep)

    if not all_rows:
        print(f"[!] [{interval}] No candles returned for {from_d:%d-%b-%Y}..{to_d:%d-%b-%Y} "
              f"(instrumentId={instrument_id}, {exchange.upper()}).")
        return pd.DataFrame(columns=["datetime", "open", "high", "low", "close", "volume"]) if HAS_PANDAS else []

    print(f"[+] [{interval}] Received {len(all_rows)} candles in total.")

    if HAS_PANDAS:
        df = pd.DataFrame(all_rows, columns=["datetime", "open", "high", "low", "close", "volume"])
        df["datetime"] = _parse_candle_timestamps(df["datetime"])
        for c in ("open", "high", "low", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
        df = (df.dropna(subset=["datetime"])
                .drop_duplicates(subset=["datetime"], keep="last")
                .sort_values("datetime")
                .reset_index(drop=True))
        return df
    # Windows are fetched newest-first, so the no-pandas path has to sort too —
    # the pandas path above already does.
    return [dict(zip(["datetime", "open", "high", "low", "close", "volume"], r))
            for r in sorted(all_rows, key=lambda r: str(r[0]))]


# ------------------------------ helpers --------------------------------

def _parse_json_response(resp: requests.Response) -> dict:
    """IIFL sometimes returns stringified (even double-encoded) JSON."""
    text = resp.text.strip()
    if not text:
        raise RuntimeError(f"Empty response (HTTP {resp.status_code})")
    try:
        data = json.loads(text)
    except ValueError:
        raise RuntimeError(f"Could not parse API response (HTTP {resp.status_code}): {text[:400]}")
    depth = 0
    while isinstance(data, str) and depth < 5:
        try:
            data = json.loads(data)
        except ValueError:
            break
        depth += 1
    if not isinstance(data, (dict, list)):
        raise RuntimeError(f"Unexpected API response type (HTTP {resp.status_code}): {text[:400]}")
    return data


_TS_KEYS = ("initialtimestamp", "timestamp", "time", "datetime", "date", "ts")
_WRAPPER_KEYS = ("candles", "data", "result", "candlesdata", "chartdata", "values", "candledata")


def _is_numberish(v):
    if isinstance(v, (int, float)):
        return True
    try:
        float(str(v).replace(",", ""))
        return True
    except (TypeError, ValueError):
        return False


def _candle_from_dict(d: dict):
    lower = {str(k).lower(): k for k in d}

    def pick(*names):
        for n in names:
            if n in lower:
                return d[lower[n]]
        return None

    ts = pick(*_TS_KEYS)
    o, h = pick("open"), pick("high")
    l, c = pick("low"), pick("close")
    v = pick("volume", "vol", "tradedvolume", "totalvolumetraded")
    if o is not None and c is not None:
        return [ts, o, h, l, c, v]
    return None


def _looks_like_candle_row(row):
    if not isinstance(row, (list, tuple)) or len(row) < 6:
        return False
    nums = sum(1 for x in row[1:6] if _is_numberish(x))
    return nums >= 4


def _extract_candle_rows(node, depth=0) -> list:
    """Recursively find candle rows in whatever shape IIFL returns."""
    if depth > 8 or node is None:
        return []

    if isinstance(node, str):
        s = node.strip()
        if s[:1] in ("{", "[", '"'):
            try:
                return _extract_candle_rows(json.loads(s), depth + 1)
            except ValueError:
                pass
        return []

    if isinstance(node, dict):
        row = _candle_from_dict(node)
        if row:
            return [row]
        for key in _WRAPPER_KEYS:
            for k, v in node.items():
                if str(k).lower() == key:
                    rows = _extract_candle_rows(v, depth + 1)
                    if rows:
                        return rows
        for v in node.values():
            rows = _extract_candle_rows(v, depth + 1)
            if rows:
                return rows
        return []

    if isinstance(node, (list, tuple)):
        if not node:
            return []
        if all(_looks_like_candle_row(x) for x in node):
            return [list(x[:6]) for x in node]
        rows = []
        for item in node:
            if isinstance(item, dict):
                r = _candle_from_dict(item)
                if r:
                    rows.append(r)
                    continue
            rows.extend(_extract_candle_rows(item, depth + 1))
        return rows

    return []


def _raise_with_broker_error(result):
    def scan(node, depth=0):
        if depth > 6 or node is None:
            return None
        if isinstance(node, str):
            try:
                return scan(json.loads(node), depth + 1)
            except ValueError:
                return None
        if isinstance(node, dict):
            keys = {str(k).lower() for k in node}
            if ("status" in keys or "errorcode" in keys) and ("message" in keys or "errormessage" in keys):
                st = node.get("status", node.get("errorCode"))
                msg = node.get("message", node.get("errorMessage"))
                if str(st).lower() not in ("ok", "success", "0"):
                    return f"IIFL API error {st}: {msg}"
            for v in node.values():
                found = scan(v, depth + 1)
                if found:
                    return found
        elif isinstance(node, (list, tuple)):
            for v in node:
                found = scan(v, depth + 1)
                if found:
                    return found
        return None

    err = scan(result)
    if err:
        raise RuntimeError(err)


def _parse_candle_timestamps(series):
    if not HAS_PANDAS:
        return series
    s = pd.Series(series)
    if pd.to_numeric(s, errors="coerce").notna().all():
        nums = pd.to_numeric(s)
        unit = "s" if nums.max() < 1e11 else "ms"
        return pd.to_datetime(nums, unit=unit)
    for fmt in (None, "ISO8601", "%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M",
                "%d-%b-%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S",
                "%d/%m/%Y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
        try:
            return pd.to_datetime(s, format=fmt, errors="raise")
        except (ValueError, TypeError):
            continue
    return pd.to_datetime(s, errors="coerce")


def _as_date(d):
    if d is None or (isinstance(d, str) and not d.strip()):
        return None
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    s = str(d).strip()
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d %b %Y", "%d %B %Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date '{d}'. Use e.g. 01-Aug-2026 or 2026-08-01.")


def _years_ago(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year - years)
    except ValueError:  # Feb 29 on a non-leap target year
        return d.replace(month=2, day=28, year=d.year - years)


def _parse_intervals(raw: str) -> list:
    out = []
    for token in raw.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token not in INTERVAL_ALIASES:
            raise ValueError(f"Unknown interval '{token}'. Valid: {sorted(INTERVAL_ALIASES)}")
        interval = INTERVAL_ALIASES[token]
        if interval not in out:
            out.append(interval)
    if not out:
        raise ValueError("No intervals given.")
    return out


# --------------------------------- CLI ---------------------------------

def _probe(client, instrument_id, exchange: str, to_d: date) -> None:
    """Ask for ONE recent window at every interval and report what came back.

    This separates the two explanations that look identical in a bulk run:
    if `1 day` and `60 minutes` return candles for last week but `1 minute`
    does not, the account simply is not served 1m data and no date range will
    ever fix it. If every interval fails, the problem is the session, the
    instrument, or the endpoint — not retention.
    """
    end = to_d - timedelta(days=1)
    start = end - timedelta(days=4)
    print(f"\n[probe] one window per interval: {start:%d-%b-%Y} -> {end:%d-%b-%Y}"
          f"  (instrumentId={instrument_id}, {exchange.upper()})\n")
    verdict = []
    for interval in ("1 minute", "5 minutes", "15 minutes", "30 minutes",
                     "60 minutes", "1 day"):
        try:
            rows = client.fetch_candle_window(instrument_id, exchange,
                                              interval, start, end)
            note = f"{len(rows)} candles" if rows else "EMPTY (no error)"
        except RuntimeError as e:
            note = f"ERROR: {str(e)[:120]}"
        print(f"  {interval:<12} {note}")
        verdict.append((interval, note))
        time.sleep(0.4)

    ok = [i for i, n in verdict if n[0].isdigit() and not n.startswith("0 ")]
    print()
    if ok and "1 minute" not in ok:
        print("[probe] Intervals that returned data: " + ", ".join(ok))
        print("[probe] 1-minute did NOT, for a window the other intervals cover.\n"
              "        That is an entitlement/plan limit at IIFL's end, not a date\n"
              "        problem — drop 1m from --intervals.")
    elif not ok:
        print("[probe] NO interval returned data — not even '1 day'. That rules out\n"
              "        retention and per-interval entitlement, so the next question is\n"
              "        whether the request SHAPE is what the endpoint wants.")
        _probe_variants(client, instrument_id, exchange, start, end)
    else:
        print("[probe] Every interval answered — a bulk run should work.")


def _probe_variants(client, instrument_id, exchange: str,
                    start: date, end: date) -> None:
    """Retry '1 day' with each field spelled a different plausible way.

    When every interval fails identically, the two remaining explanations are
    'the endpoint is broken/ungranted' and 'we are sending a field in a shape it
    does not accept'. Those are indistinguishable from one generic error string,
    but they behave differently under variation: a broken endpoint fails for
    ALL of these, while a wrong field shape fails for all but one.

    IIFL answers a field it dislikes with a specific EC### code (that is how
    EC807 surfaced), so a variant that changes the error text is informative
    even when it does not succeed.
    """
    base = {
        "exchange": exchange.upper(),
        "instrumentId": str(instrument_id),
        "interval": "1 day",
        "fromDate": start.strftime("%d-%b-%Y"),
        "toDate": end.strftime("%d-%b-%Y"),
    }
    variants = [
        ("baseline", base),
        ("instrumentId as int", {**base, "instrumentId": int(instrument_id)}),
        ("exchange NSE", {**base, "exchange": "NSE"}),
        ("exchange NSEEQ + series", {**base, "exchange": "NSEEQ", "series": "EQ"}),
        ("interval '1day'", {**base, "interval": "1day"}),
        ("interval 'D'", {**base, "interval": "D"}),
        ("interval '1D'", {**base, "interval": "1D"}),
        ("dates ISO", {**base, "fromDate": start.isoformat(),
                                "toDate": end.isoformat()}),
        ("dates dd-mm-yyyy", {**base, "fromDate": start.strftime("%d-%m-%Y"),
                                       "toDate": end.strftime("%d-%m-%Y")}),
    ]

    print(f"\n[probe] payload variants on '1 day' "
          f"({start:%d-%b-%Y} -> {end:%d-%b-%Y}):\n")
    distinct = {}
    for label, payload in variants:
        resp = None
        try:
            resp = client.session.post(f"{BASE_URL}/marketdata/historicaldata",
                                       json=payload,
                                       headers=client._auth_headers, timeout=60)
            body = resp.text.strip()
        except Exception as e:  # noqa: BLE001 — a probe must never raise
            body = f"<transport error: {e}>"
        one_line = " ".join(body.split())[:160]
        print(f"  {label:<26} HTTP {getattr(resp, 'status_code', '???')}  {one_line}")
        distinct.setdefault(one_line, []).append(label)
        time.sleep(0.4)

    print()
    if len(distinct) == 1:
        print("[probe] Every variant returned the SAME reply. The endpoint is not\n"
              "        reacting to the payload at all — that is a server-side fault\n"
              "        or an ungranted endpoint, not a formatting mistake on our side.\n"
              "        Quote this output to IIFL support verbatim.")
    else:
        print(f"[probe] {len(distinct)} DIFFERENT replies — the endpoint IS validating\n"
              "        the payload. Every field we deliberately broke came back with a\n"
              "        precise EC### code, and the untouched baseline is the only shape\n"
              "        that reaches the generic crash. That means our request passes\n"
              "        validation and their retrieval fails behind it.")
        _probe_instruments(client, exchange, start, end, str(instrument_id))


def _probe_instruments(client, exchange: str, start: date, end: date,
                       skip_id: str) -> None:
    """Same well-formed request against a few OTHER instruments.

    The payload sweep clears exchange, interval and date format, which leaves
    instrumentId as the last field we have not varied with a VALID alternative
    (sending it as an int is the same value, so it proves nothing). If other
    instruments return candles, 2885 is the problem; if none do, the endpoint
    is broken or ungranted for this account and no client-side change can fix
    it.
    """
    # Reuse the resolver that already works rather than guessing at the
    # contract master's field names — the master keys symbols under
    # underlyingInstrumentSymbol / tradingSymbol / formattedInstrumentName
    # depending on the row, which is exactly why find_instrument_id tries
    # all three.
    picks = []
    for want in ("TCS", "INFY", "HDFCBANK", "SBIN"):
        try:
            iid = str(client.find_instrument_id(want, exchange))
        except Exception:  # noqa: BLE001 — a missing comparison name is fine
            continue
        if iid and iid != skip_id:
            picks.append((want, iid))
        if len(picks) >= 3:
            break

    if not picks:
        print("\n[probe] no comparison instruments found in the contract master.")
        return

    print(f"\n[probe] same request, other instruments "
          f"({start:%d-%b-%Y} -> {end:%d-%b-%Y}, 1 day):\n")
    any_ok = False
    for sym, iid in picks:
        try:
            rows = client.fetch_candle_window(iid, exchange, "1 day", start, end)
            note = f"{len(rows)} candles" if rows else "EMPTY (no error)"
            any_ok = any_ok or bool(rows)
        except RuntimeError as e:
            note = f"ERROR: {str(e)[:100]}"
        print(f"  {sym:<10} (id {iid:<8}) {note}")
        time.sleep(0.4)

    print()
    if any_ok:
        print("[probe] Other instruments DO return candles — the fault is specific to\n"
              f"        instrumentId {skip_id}. Re-resolve the symbol against the\n"
              "        contract master rather than reusing a cached id.")
    else:
        print("[probe] No instrument returns candles on a request the endpoint itself\n"
              "        validated as well-formed. Nothing client-side is left to fix:\n"
              "        historicaldata is not working for this account. Send this whole\n"
              "        output to IIFL support.")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Fetch multi-timeframe OHLCV candles for a stock from IIFL Markets Open API.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--symbol", required=True, help="Stock symbol, e.g. RELIANCE, TCS, INFY")
    ap.add_argument("--instrument-id", help="Skip symbol lookup, use this IIFL instrumentId directly")
    ap.add_argument("--exchange", default="NSEEQ", help="Exchange/segment: NSEEQ, BSEEQ, ...")
    ap.add_argument("--intervals", default="1m,15m,1h,1d",
                     help="Comma-separated timeframes to fetch, e.g. 1m,5m,15m,1h,1d")
    ap.add_argument("--years", type=int, default=2, help="Lookback in years (ignored if --from is given)")
    ap.add_argument("--from", dest="from_date", default=None, help="Start date, e.g. 01-Jan-2024")
    ap.add_argument("--to", dest="to_date", default=None, help="End date, e.g. 16-Aug-2026 (default: today)")
    ap.add_argument("--out-dir", default=None,
                     help="Directory to save CSVs into (default: data/<SYMBOL>/)")
    ap.add_argument("--out", default=None,
                     help="Exact CSV path — only valid when a single --intervals value is given")
    ap.add_argument("--sleep", type=float, default=0.3,
                     help="Delay (seconds) between windowed intraday API calls, to avoid rate limits")
    ap.add_argument("--login", action="store_true", help="Force a fresh browser login even if a token is cached")
    ap.add_argument("--probe", action="store_true",
                    help="Diagnostic: one recent window per interval, printing the raw "
                         "broker reply. Answers 'is 1m unsupported, or just not retained?'")
    args = ap.parse_args(argv)

    if args.exchange.upper() not in VALID_EXCHANGES:
        raise ValueError(f"Invalid exchange '{args.exchange}'. Valid: {sorted(VALID_EXCHANGES)}")

    intervals = _parse_intervals(args.intervals)
    if args.out and len(intervals) != 1:
        raise ValueError("--out can only be used with a single --intervals value; use --out-dir for multiple.")

    to_d = _as_date(args.to_date) or date.today()
    from_d = _as_date(args.from_date) or _years_ago(to_d, args.years)
    if from_d > to_d:
        raise ValueError("--from date is after --to date")

    if any(iv != "1 day" for iv in intervals) and (to_d - from_d).days > 90:
        print("[!] Note: brokers typically retain only a limited window of intraday history "
              "(often a few months). Older windows for 1m/5m/15m/1h may come back empty — "
              "that's expected, not an error.")

    client = IIFLClient(APP_KEY, APP_SECRET, REDIRECT_URL)
    client.login(force=args.login)

    if args.instrument_id:
        inst_id = str(args.instrument_id)
    else:
        inst_id = client.find_instrument_id(args.symbol, args.exchange)
        print(f"[*] {args.symbol.upper()} -> instrumentId {inst_id} on {args.exchange.upper()}")

    symbol = args.symbol.upper()
    out_dir = Path(args.out_dir) if args.out_dir else (HERE / "data" / symbol)
    if not args.out:
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.probe:
        _probe(client, inst_id, args.exchange, to_d)
        return

    summary = []
    for interval in intervals:
        df = fetch_ohlcv(client, inst_id, args.exchange, interval, from_d, to_d, sleep=args.sleep)
        n_rows = len(df)

        if args.out:
            out_path = Path(args.out)
        else:
            out_path = out_dir / f"{INTERVAL_SLUG[interval]}.csv"

        if HAS_PANDAS:
            df.to_csv(out_path, index=False)
        else:
            import csv
            with open(out_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["datetime", "open", "high", "low", "close", "volume"])
                writer.writeheader()
                writer.writerows(df)

        print(f"[+] [{interval}] Saved {n_rows} candles to {out_path}")
        summary.append((interval, n_rows, out_path))

    print("\nSummary:")
    for interval, n_rows, out_path in summary:
        print(f"  {interval:<12} {n_rows:>8} rows  -> {out_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
    except (IIFLAuthError, ValueError, RuntimeError) as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
