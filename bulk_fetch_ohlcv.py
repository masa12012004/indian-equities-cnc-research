#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bulk_fetch_ohlcv.py — Resumable bulk downloader of daily OHLCV for every stock
in the screened universe, feeding swing_signals.py.

Reads the union of NSE symbols from data/universe/S*_screener_*.csv, resolves
each to its IIFL instrumentId using the cached NSEEQ contract master (offline),
and downloads ~N years of daily candles into data/raw/<SYMBOL>.csv. It is
resumable: symbols whose CSV already exists are skipped unless --refresh.

Auth: reuses today's cached IIFL session token if present. If the token is
stale it does NOT silently open a browser — it prints the one login command and
exits, so this can be run unattended. Pass --login to do the interactive
browser+OTP login yourself.

Usage
-----
    python bulk_fetch_ohlcv.py --dry-run        # resolve symbols, no network
    python iifl_fetch_ohlcv.py --symbol RELIANCE --login   # refresh the daily token
    python bulk_fetch_ohlcv.py                  # fetch all missing symbols
    python bulk_fetch_ohlcv.py --years 5 --refresh
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd

from iifl_fetch_ohlcv import (APP_KEY, APP_SECRET, REDIRECT_URL, IIFLClient,
                              _years_ago, fetch_ohlcv)

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "data" / "raw"
CONTRACTS = HERE / "iifl_contracts_NSEEQ.json"


def universe_symbols() -> list[str]:
    syms: set[str] = set()
    for f in sorted(glob.glob(str(HERE / "data" / "universe" / "S*_screener_*.csv"))):
        d = pd.read_csv(f)
        if "nse_symbol" in d.columns:
            syms |= {str(s).strip().upper() for s in d["nse_symbol"].dropna()}
    return sorted(syms)


def build_resolver() -> dict[str, str]:
    """symbol -> instrumentId, from the cached NSEEQ contract master (offline).
    Mirrors IIFLClient.find_instrument_id's key preference; prefers series EQ."""
    if not CONTRACTS.is_file():
        raise SystemExit(
            f"Missing {CONTRACTS.name}. Run once:  python iifl_fetch_ohlcv.py "
            "--symbol RELIANCE  (downloads the NSEEQ contract master).")
    instruments = json.loads(CONTRACTS.read_text(encoding="utf-8"))
    resolver: dict[str, str] = {}
    for key in ("underlyingInstrumentSymbol", "tradingSymbol", "formattedInstrumentName"):
        for inst in instruments:
            sym = str(inst.get(key) or "").upper().strip()
            iid = inst.get("instrumentId")
            if not sym or not iid or sym in resolver:
                continue
            # prefer the cash EQ series when duplicates exist
            if inst.get("series") not in (None, "EQ") and sym in resolver:
                continue
            resolver[sym] = str(iid)
    return resolver


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bulk daily OHLCV downloader for the universe.")
    # DEFAULT IS 10 YEARS, DELIBERATELY.
    # ret_252 / mom_12_1 need 252 bars of warm-up and the HMM needs a few
    # hundred dates. On a 2-year panel those features are NaN for half the rows
    # and the whole feature layer measures almost nothing — a `--years 2`
    # refresh silently truncated this project from 1.3M feature rows to 344k
    # and dropped top-20 median |IC| from a usable number to 0.019. Depth is
    # not optional here; it is the difference between a model and noise.
    ap.add_argument("--years", type=int, default=10, help="daily history lookback")
    ap.add_argument("--refresh", action="store_true", help="re-fetch even if a CSV already exists")
    ap.add_argument("--since-last", action="store_true",
                    help="INCREMENTAL: fetch only bars after each CSV's last date "
                         "and append. Minutes instead of half an hour.")
    ap.add_argument("--login", action="store_true", help="do the interactive IIFL browser+OTP login")
    ap.add_argument("--dry-run", action="store_true", help="resolve symbols only; no auth, no network")
    ap.add_argument("--limit", type=int, default=0, help="fetch at most this many (0 = all)")
    ap.add_argument("--sleep", type=float, default=0.5, help="seconds between symbols (rate limit)")
    args = ap.parse_args(argv)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    symbols = universe_symbols()
    resolver = build_resolver()

    resolved = [(s, resolver[s]) for s in symbols if s in resolver]
    unresolved = [s for s in symbols if s not in resolver]
    print(f"[*] Universe: {len(symbols)} symbols | resolved to NSE instrumentId: "
          f"{len(resolved)} | unresolved: {len(unresolved)}")
    if unresolved:
        print(f"    unresolved (first 15): {unresolved[:15]}")

    if args.since_last:
        todo = list(resolved)          # every symbol, but only its missing tail
    else:
        todo = [(s, iid) for s, iid in resolved
                if args.refresh or not (RAW_DIR / f"{s}.csv").is_file()]
    have = len(resolved) - len(todo)
    print(f"[*] Already on disk: {have} | to fetch: {len(todo)}"
          + ("  (incremental tails only)" if args.since_last else ""))
    if args.limit:
        todo = todo[:args.limit]

    if args.dry_run:
        _write_manifest([(s, "resolved", iid) for s, iid in resolved]
                        + [(s, "unresolved", "") for s in unresolved])
        print("[i] --dry-run: resolution written to data/raw/_fetch_manifest.csv. No fetch performed.")
        return

    # --- auth (no silent browser) ---
    client = IIFLClient(APP_KEY, APP_SECRET, REDIRECT_URL)
    tok = client._load_cached_token()
    if tok:
        client.token = tok
        print("[*] Using today's cached IIFL session token.")
    elif args.login:
        client.login(force=True)
    else:
        raise SystemExit(
            "No valid IIFL session for today. Refresh the token once (browser + OTP):\n"
            "    python iifl_fetch_ohlcv.py --symbol RELIANCE --login\n"
            "then re-run:  python bulk_fetch_ohlcv.py")

    full_from, to_d = _years_ago(date.today(), args.years), date.today()
    results, ok, fail, skipped, appended = [], 0, 0, 0, 0
    for i, (sym, iid) in enumerate(todo, 1):
        path = RAW_DIR / f"{sym}.csv"
        from_d, tail_only = full_from, False
        if args.since_last:
            last = _last_date(path)
            if last is not None:
                if last >= to_d:
                    results.append((sym, "current", iid)); skipped += 1
                    continue
                # a few days of overlap so a late-arriving/revised bar is picked
                # up; the merge de-duplicates on date anyway
                from_d, tail_only = last - pd.Timedelta(days=5), True
                from_d = from_d.date() if hasattr(from_d, "date") else from_d
        try:
            df = fetch_ohlcv(client, iid, "NSEEQ", "1 day", from_d, to_d, sleep=0)
            if df is None or len(df) == 0:
                results.append((sym, "empty", iid)); fail += 1
            elif tail_only:
                merged = _merge_tail(path, df)
                merged.to_csv(path, index=False)
                results.append((sym, f"appended:{len(merged)}", iid))
                ok += 1; appended += 1
            else:
                df.to_csv(path, index=False)
                results.append((sym, f"ok:{len(df)}", iid)); ok += 1
        except Exception as e:
            results.append((sym, f"error:{str(e)[:80]}", iid)); fail += 1
        if i % 25 == 0 or i == len(todo):
            print(f"    [{i}/{len(todo)}] ok={ok} fail={fail} current={skipped}  last={sym}")
        if args.sleep:
            time.sleep(args.sleep)

    _write_manifest(results)
    print(f"[+] Done. Fetched {ok} (appended {appended}), already-current {skipped}, "
          f"failed {fail}. Manifest: data/raw/_fetch_manifest.csv")
    print("[i] Now run:  python -m src.orchestration.cli ingest")


def _date_col(df: pd.DataFrame) -> str | None:
    for c in ("datetime", "date", "Date", "DateTime", "timestamp"):
        if c in df.columns:
            return c
    return None


def _last_date(path: Path):
    """Last bar date already on disk, or None if the file is absent/unreadable."""
    if not path.is_file():
        return None
    try:
        d = pd.read_csv(path)
        col = _date_col(d)
        if not col or d.empty:
            return None
        return pd.to_datetime(d[col], errors="coerce").max().normalize()
    except Exception:  # noqa: BLE001 — a corrupt file just forces a full refetch
        return None


def _merge_tail(path: Path, fresh: pd.DataFrame) -> pd.DataFrame:
    """Existing rows + new tail, de-duplicated on date, newest row winning.

    Keeping the FRESH row on a duplicate date matters: IIFL revises the current
    session's bar intraday, so the later fetch is the more correct one.
    """
    fresh = fresh.copy()
    old = pd.read_csv(path)
    col = _date_col(fresh) or _date_col(old)
    if col is None:
        return fresh
    for d in (old, fresh):
        d[col] = pd.to_datetime(d[col], errors="coerce")
    both = pd.concat([old, fresh], ignore_index=True)
    both = both.dropna(subset=[col])
    both = (both.drop_duplicates(subset=[col], keep="last")
                .sort_values(col)
                .reset_index(drop=True))
    return both


def _write_manifest(rows: list[tuple[str, str, str]]):
    pd.DataFrame(rows, columns=["nse_symbol", "status", "instrument_id"]).to_csv(
        RAW_DIR / "_fetch_manifest.csv", index=False)


if __name__ == "__main__":
    main()
