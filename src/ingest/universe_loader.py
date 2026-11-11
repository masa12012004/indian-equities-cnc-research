"""Phase 1 — universe loader.

Reads the five normalised screen CSVs in data/universe/, unions them to one row
per NSE symbol tagged with all sleeve memberships and n_screens_hit (a
multi-sleeve hit is itself a feature, per the spec), and writes a `universe`
table into the store. BSE-only rows (no NSE symbol) are dropped and counted.
"""

from __future__ import annotations

import glob

import duckdb
import pandas as pd

from src.orchestration.config import PROJECT_ROOT

UNIVERSE_DIR = PROJECT_ROOT / "data" / "universe"


def load_universe_frame() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(UNIVERSE_DIR / "S*_screener_*.csv"))):
        d = pd.read_csv(f)
        if "nse_symbol" not in d.columns:
            continue
        keep = [c for c in ("nse_symbol", "company_name", "screen_id",
                            "market_cap_cr", "sector", "industry") if c in d.columns]
        frames.append(d[keep])
    if not frames:
        return pd.DataFrame()
    u = pd.concat(frames, ignore_index=True)
    u = u.dropna(subset=["nse_symbol"])
    u["nse_symbol"] = u["nse_symbol"].astype(str).str.strip().str.upper()

    grp = u.groupby("nse_symbol")
    out = pd.DataFrame({
        "company_name": grp["company_name"].first(),
        "sleeves": grp["screen_id"].apply(lambda s: ",".join(sorted(set(s.dropna())))),
        "n_screens_hit": grp["screen_id"].nunique(),
        "market_cap_cr": grp["market_cap_cr"].max() if "market_cap_cr" in u else pd.NA,
    }).reset_index()
    return out


def build_universe_table(con: duckdb.DuckDBPyConnection) -> int:
    df = load_universe_frame()  # noqa: F841 (referenced by DuckDB below)
    con.execute("CREATE OR REPLACE TABLE universe AS SELECT * FROM df")
    return con.execute("SELECT count(*) FROM universe").fetchone()[0]
