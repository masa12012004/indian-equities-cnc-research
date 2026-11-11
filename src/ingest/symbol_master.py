"""Phase 1 — symbol master / mapping table.

Builds NSE symbol -> IIFL instrumentId / IIFL trading symbol / Kite trading
symbol / name / series from the cached IIFL NSEEQ contract master. ISIN is not
present in IIFL's free contract file, so that column is left null and the gap is
documented in the Phase 1 report (Kite executes on the base symbol, which we
have). Kite's tradingsymbol equals the base NSE symbol.
"""

from __future__ import annotations

import json

import duckdb
import pandas as pd

from src.orchestration.config import PROJECT_ROOT

CONTRACTS = PROJECT_ROOT / "iifl_contracts_NSEEQ.json"


def build_symbol_master(con: duckdb.DuckDBPyConnection) -> int:
    if not CONTRACTS.is_file():
        raise FileNotFoundError(f"{CONTRACTS} missing — run iifl_fetch_ohlcv.py once.")
    rows = json.loads(CONTRACTS.read_text(encoding="utf-8"))
    recs = {}
    for r in rows:
        sym = str(r.get("underlyingInstrumentSymbol") or "").upper().strip()
        iid = r.get("instrumentId")
        if not sym or not iid:
            continue
        # prefer the cash EQ series when a symbol appears more than once
        if sym in recs and r.get("series") != "EQ":
            continue
        recs[sym] = {
            "nse_symbol": sym,
            "isin": None,
            "iifl_instrument_id": str(iid),
            "iifl_trading_symbol": str(r.get("tradingSymbol") or ""),
            "kite_trading_symbol": sym,
            "company_name": str(r.get("formattedInstrumentName") or ""),
            "series": str(r.get("series") or ""),
            "lot_size": _to_int(r.get("lotSize")),
            "tick_size": _to_float(r.get("tickSize")),
        }
    df = pd.DataFrame(list(recs.values()))  # noqa: F841 (used by DuckDB below)
    con.execute("CREATE OR REPLACE TABLE symbol_master AS SELECT * FROM df")
    return len(recs)


def _to_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
