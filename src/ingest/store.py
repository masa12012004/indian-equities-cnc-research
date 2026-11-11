"""Phase 1 — DuckDB + Parquet OHLCV store.

Ingests the per-symbol daily CSVs in data/raw/ into a single DuckDB database and
exports a Parquet dataset partitioned by year (the internal store the spec
mandates instead of loose CSVs). DuckDB reads the CSVs natively, so the full
panel is never materialised in pandas — well within the 5 GB budget.

IIFL's daily history is already split/bonus adjusted (verified: RELIANCE's 1:1
bonus shows no discontinuity), so `close` here is the ADJUSTED series. An
unadjusted series is not available free from IIFL; see corp_actions.py.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from src.orchestration.config import PROJECT_ROOT

STORE_DIR = PROJECT_ROOT / "data" / "store"
DB_PATH = STORE_DIR / "market.duckdb"
PARQUET_DIR = STORE_DIR / "ohlcv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the store with a bounded memory budget that spills to disk. On this
    8 GB laptop (browser open) an unbounded DuckDB OOMs when other work — e.g. a
    news/FinBERT run — is holding RAM; a limit + temp dir makes it spill instead."""
    STORE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = STORE_DIR / "tmp"
    tmp.mkdir(exist_ok=True)
    con = duckdb.connect(str(DB_PATH), read_only=read_only)
    con.execute("PRAGMA memory_limit='2GB'")
    con.execute("PRAGMA threads=2")
    con.execute(f"PRAGMA temp_directory='{tmp.as_posix()}'")
    return con


def ingest_raw(con: duckdb.DuckDBPyConnection) -> int:
    """(Re)build the `ohlcv` table from every data/raw/<SYMBOL>.csv. Symbol is
    parsed from the filename; the fetch manifest and other underscore files are
    excluded. Duplicate (symbol, date) rows are collapsed to one daily bar."""
    # explicit file list excluding underscore files (e.g. _fetch_manifest.csv);
    # all OHLCV files share one schema, so union_by_name (memory-heavy) is unneeded
    files = sorted(p.as_posix() for p in RAW_DIR.glob("*.csv") if not p.name.startswith("_"))
    if not files:
        raise RuntimeError(f"No OHLCV CSVs in {RAW_DIR} — run bulk_fetch_ohlcv.py first.")
    file_list = "[" + ", ".join(f"'{f}'" for f in files) + "]"
    con.execute(f"""
        CREATE OR REPLACE TABLE ohlcv_stg AS
        SELECT
            upper(regexp_replace(parse_filename(filename), '\\.csv$', '')) AS symbol,
            CAST(datetime AS DATE) AS date,
            open::DOUBLE   AS open,
            high::DOUBLE   AS high,
            low::DOUBLE    AS low,
            close::DOUBLE  AS close,
            volume::DOUBLE AS volume
        FROM read_csv_auto({file_list}, filename=true)
        WHERE datetime IS NOT NULL AND close IS NOT NULL
    """)
    con.execute("""
        CREATE OR REPLACE TABLE ohlcv AS
        SELECT symbol, date,
               first(open  ORDER BY date) AS open,
               max(high)                  AS high,
               min(low)                   AS low,
               last(close ORDER BY date)  AS close,
               sum(volume)                AS volume
        FROM ohlcv_stg
        GROUP BY symbol, date
        ORDER BY symbol, date
    """)
    con.execute("DROP TABLE ohlcv_stg")
    return con.execute("SELECT count(*) FROM ohlcv").fetchone()[0]


def export_parquet(con: duckdb.DuckDBPyConnection) -> Path:
    """Write the adjusted panel to a year-partitioned Parquet dataset."""
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (SELECT *, year(date) AS year FROM ohlcv)
        TO '{PARQUET_DIR.as_posix()}'
        (FORMAT PARQUET, PARTITION_BY (year), OVERWRITE_OR_IGNORE 1)
    """)
    return PARQUET_DIR


def coverage(con: duckdb.DuckDBPyConnection):
    """Per-symbol row count and date range."""
    return con.execute("""
        SELECT symbol, count(*) AS n_bars, min(date) AS first_date, max(date) AS last_date
        FROM ohlcv GROUP BY symbol ORDER BY symbol
    """).df()
