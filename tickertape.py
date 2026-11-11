"""
Tickertape ingestion.

Two entry points:

  load_screen_csv(path, screen_id)   -> normalised DataFrame from a manual export  [PRIMARY]
  TickertapeReplayClient(curl_file)  -> replays an authenticated browser request   [OPTIONAL]

The CSV path is the one you should rely on. The replay client exists for unattended
monthly runs and will break whenever Tickertape changes their frontend; that is
expected and is why it is not the default.
"""

from __future__ import annotations

import json
import logging
import re
import shlex
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------
# Column normalisation
# --------------------------------------------------------------------------------------

# Maps normalised Tickertape header -> canonical internal name.
# Keys are lowercased, en/em dashes folded to "-", whitespace collapsed.
COLUMN_MAP: dict[str, str] = {
    "name": "company_name",
    "ticker": "nse_symbol",
    "sub-sector": "sub_sector",
    "sector": "sector",
    "market cap": "market_cap_cr",
    "close price": "close_price",
    "pe ratio": "pe_ratio",
    "pb ratio": "pb_ratio",
    "ev/ebitda": "ev_ebitda",
    "peg ratio": "peg_ratio",
    "dividend yield": "dividend_yield",
    "1d return": "ret_1d",
    "1w return": "ret_1w",
    "1m return": "ret_1m",
    "3m return": "ret_3m",
    "6m return": "ret_6m",
    "1y return": "ret_1y",
    "3y return": "ret_3y",
    "5y return": "ret_5y",
    "return on equity": "roe",
    "roce": "roce",
    "return on capital employed": "roce",
    "return on assets": "roa",
    "debt to equity": "debt_to_equity",
    "interest coverage ratio": "interest_coverage",
    "net profit margin": "net_profit_margin",
    "operating profit margin": "operating_profit_margin",
    "current ratio": "current_ratio",
    "1m average volume": "avg_volume_1m",
    "volume": "volume",
    "pledged promoter holdings": "pledged_promoter_pct",
    "promoter holding": "promoter_holding_pct",
    "fii holding": "fii_holding_pct",
    "dii holding": "dii_holding_pct",
    "mf holding": "mf_holding_pct",
    "50d sma": "sma_50",
    "100d sma": "sma_100",
    "200d sma": "sma_200",
    "rsi-14d": "rsi_14",
    "rsi 14d": "rsi_14",
    "rsi": "rsi_14",
    "macd": "macd",
    "beta": "beta_1y",
    "1y beta": "beta_1y",
    "volatility": "volatility_1y",
    "1y volatility": "volatility_1y",
    "net income growth yoy": "net_income_growth_yoy",
    "revenue growth yoy": "revenue_growth_yoy",
    "net income growth qoq": "net_income_growth_qoq",
    "revenue growth qoq": "revenue_growth_qoq",
    "5y revenue cagr": "revenue_cagr_5y",
}

# Columns that must survive normalisation for downstream code to work at all.
REQUIRED = ["nse_symbol", "company_name"]

# Tickertape sometimes suffixes derivative/series info; strip it for NSE matching.
_SYMBOL_CLEAN = re.compile(r"[^A-Z0-9&\-]")


def _norm_header(h: str) -> str:
    """Lowercase, fold unicode dashes, collapse whitespace, strip quotes."""
    h = unicodedata.normalize("NFKD", str(h))
    h = h.replace("\u2013", "-").replace("\u2014", "-").replace("\u2012", "-")
    h = h.replace("\u00a0", " ")
    h = h.strip().strip('"').strip("'")
    h = re.sub(r"\s*-\s*", "-", h)  # "RSI – 14D" -> "RSI-14D", "Sub-Sector" -> "Sub-Sector"
    h = re.sub(r"\s+", " ", h)
    return h.lower().strip()


def _to_float(s: pd.Series) -> pd.Series:
    """Tickertape exports numerics as quoted strings, sometimes with %/₹/commas."""
    if s.dtype.kind in "if":
        return s.astype("float64")
    cleaned = (
        s.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace("\u20b9", "", regex=False)
        .str.replace("Cr", "", regex=False)
        .str.strip()
        .replace({"": None, "-": None, "--": None, "NA": None, "N/A": None, "nan": None})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def clean_symbol(sym: str) -> str:
    return _SYMBOL_CLEAN.sub("", str(sym).upper().strip())


def load_screen_csv(
    path: str | Path,
    screen_id: str,
    as_of_date: str | None = None,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Load one Tickertape screen export into canonical form.

    Tolerant by design: unknown columns are kept with a `snapshot_` prefix rather than
    dropped, because Tickertape's available fields change and a silently-dropped column
    is a silently-lost feature.

    Parameters
    ----------
    screen_id : "S1".."S5"
    as_of_date : ISO date. Inferred from the filename (..._YYYY-MM-DD.csv) if omitted.
    strict : raise if a REQUIRED column is missing, instead of warning.
    """
    path = Path(path)
    df = pd.read_csv(path, dtype=str, skipinitialspace=True)
    df = df.dropna(how="all")

    if as_of_date is None:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", path.stem)
        as_of_date = m.group(1) if m else pd.Timestamp.today().strftime("%Y-%m-%d")

    renamed, unknown = {}, []
    for col in df.columns:
        key = _norm_header(col)
        if key in COLUMN_MAP:
            renamed[col] = COLUMN_MAP[key]
        else:
            safe = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
            renamed[col] = f"snapshot_{safe}"
            unknown.append(col)

    df = df.rename(columns=renamed)

    if unknown:
        log.info("%s: %d unmapped column(s) kept as snapshot_*: %s",
                 path.name, len(unknown), unknown)

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        msg = f"{path.name}: missing required column(s) {missing}"
        if strict:
            raise ValueError(msg)
        log.error(msg)

    # Numeric coercion for everything except the identity columns.
    id_cols = {"company_name", "nse_symbol", "sub_sector", "sector"}
    for col in df.columns:
        if col not in id_cols:
            df[col] = _to_float(df[col])

    if "nse_symbol" in df.columns:
        df["nse_symbol"] = df["nse_symbol"].map(clean_symbol)
        df = df[df["nse_symbol"].astype(bool)]
        df = df.drop_duplicates(subset="nse_symbol", keep="first")

    df["screen_id"] = screen_id
    df["as_of_date"] = pd.to_datetime(as_of_date)
    df["source"] = "tickertape"

    front = [c for c in ["nse_symbol", "company_name", "sub_sector", "screen_id",
                         "as_of_date", "market_cap_cr", "close_price"] if c in df.columns]
    df = df[front + [c for c in df.columns if c not in front]]

    log.info("%s -> %d names (screen=%s, as_of=%s)", path.name, len(df), screen_id, as_of_date)
    return df.reset_index(drop=True)


def load_all_screens(universe_dir: str | Path, pattern: str = "S*_*.csv") -> pd.DataFrame:
    """
    Load every screen CSV in a directory and build the combined universe.

    Adds `n_screens_hit` and `screens` (comma-joined), which are themselves features:
    a name clearing several independent gates is qualitatively different from one
    clearing only the liquidity filter.
    """
    universe_dir = Path(universe_dir)
    files = sorted(universe_dir.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No screen CSVs matching {pattern!r} in {universe_dir}")

    frames = []
    for f in files:
        m = re.match(r"(S\d)", f.stem, flags=re.I)
        if not m:
            log.warning("Skipping %s: filename must start with S1..S5", f.name)
            continue
        frames.append(load_screen_csv(f, screen_id=m.group(1).upper()))

    long = pd.concat(frames, ignore_index=True)

    membership = (
        long.groupby("nse_symbol")["screen_id"]
        .agg(lambda s: sorted(set(s)))
        .reset_index()
        .rename(columns={"screen_id": "screen_list"})
    )
    membership["n_screens_hit"] = membership["screen_list"].str.len()
    membership["screens"] = membership["screen_list"].str.join(",")
    membership = membership.drop(columns="screen_list")

    # One row per symbol: keep the richest record (fewest NaNs).
    long = long.assign(_completeness=long.notna().sum(axis=1))
    wide = (
        long.sort_values("_completeness", ascending=False)
        .drop_duplicates(subset="nse_symbol", keep="first")
        .drop(columns=["_completeness", "screen_id"])
    )
    wide = wide.merge(membership, on="nse_symbol", how="left")

    log.info("Combined universe: %d unique names from %d screens", len(wide), len(frames))
    return wide.sort_values("nse_symbol").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Optional: authenticated request replay
# --------------------------------------------------------------------------------------

@dataclass
class ParsedCurl:
    url: str
    method: str = "GET"
    headers: dict = field(default_factory=dict)
    cookies: dict = field(default_factory=dict)
    body: str | None = None


def parse_curl(curl_text: str) -> ParsedCurl:
    """
    Parse a DevTools 'Copy as cURL (bash)' string.

    Deliberately minimal: handles -H, -b/--cookie, --data*/-d, -X. Anything exotic in
    the pasted command is ignored rather than guessed at.
    """
    text = curl_text.replace("\\\n", " ").replace("\\\r\n", " ").strip()
    tokens = shlex.split(text)
    if not tokens or tokens[0] != "curl":
        raise ValueError("Input does not look like a cURL command (must start with 'curl')")

    out = ParsedCurl(url="")
    i = 1
    while i < len(tokens):
        t = tokens[i]
        if t in ("-H", "--header"):
            i += 1
            k, _, v = tokens[i].partition(":")
            out.headers[k.strip()] = v.strip()
        elif t in ("-b", "--cookie"):
            i += 1
            for part in tokens[i].split(";"):
                if "=" in part:
                    k, _, v = part.strip().partition("=")
                    out.cookies[k.strip()] = v.strip()
        elif t in ("-d", "--data", "--data-raw", "--data-binary"):
            i += 1
            out.body = tokens[i]
            out.method = "POST"
        elif t in ("-X", "--request"):
            i += 1
            out.method = tokens[i].upper()
        elif t.startswith("http"):
            out.url = t
        i += 1

    # Cookies may also arrive inside a Cookie header.
    for hk in list(out.headers):
        if hk.lower() == "cookie":
            for part in out.headers.pop(hk).split(";"):
                if "=" in part:
                    k, _, v = part.strip().partition("=")
                    out.cookies.setdefault(k.strip(), v.strip())

    if not out.url:
        raise ValueError("No URL found in cURL command")
    return out


class TickertapeReplayClient:
    """
    Replays your own authenticated Tickertape request.

    This is not a scraper in the general sense -- it reuses the session your browser
    already established, at a human-ish request rate. Your session will expire; when
    it does, re-capture the cURL. That is the intended workflow, not a failure mode.

    Usage
    -----
        client = TickertapeReplayClient("config/tickertape_curl.txt")
        payload = client.fetch()
        df = client.to_dataframe(payload, screen_id="S2")
    """

    def __init__(self, curl_file: str | Path, min_interval_s: float = 6.0, timeout: int = 30):
        self.curl = parse_curl(Path(curl_file).read_text(encoding="utf-8"))
        self.min_interval_s = min_interval_s
        self.timeout = timeout
        self._last_call = 0.0

        import httpx  # imported lazily so CSV-only users need no HTTP dependency

        self._client = httpx.Client(
            headers=self.curl.headers,
            cookies=self.curl.cookies,
            timeout=timeout,
            follow_redirects=True,
        )

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call
        if elapsed < self.min_interval_s:
            time.sleep(self.min_interval_s - elapsed)
        self._last_call = time.monotonic()

    def fetch(self, url: str | None = None, body: str | None = None) -> dict:
        self._throttle()
        r = self._client.request(
            self.curl.method,
            url or self.curl.url,
            content=(body if body is not None else self.curl.body),
        )
        if r.status_code in (401, 403):
            raise PermissionError(
                "Tickertape returned %d -- your captured session has expired. "
                "Re-capture the cURL from DevTools." % r.status_code
            )
        if r.status_code == 429:
            raise RuntimeError("Rate limited (429). Increase min_interval_s and retry later.")
        r.raise_for_status()
        return r.json()

    @staticmethod
    def find_records(payload, min_len: int = 3) -> list[dict]:
        """
        Locate the result array inside an unknown JSON envelope.

        Tickertape nests results under keys that change between endpoints, so rather
        than hardcoding a path we walk the tree for the largest list-of-dicts.
        """
        best: list[dict] = []

        def walk(node):
            nonlocal best
            if isinstance(node, list):
                if node and all(isinstance(x, dict) for x in node) and len(node) > len(best):
                    best = node
                for x in node:
                    walk(x)
            elif isinstance(node, dict):
                for v in node.values():
                    walk(v)

        walk(payload)
        if len(best) < min_len:
            raise ValueError(
                "Could not locate a result array in the response. "
                "Dump the JSON and set the path explicitly:\n"
                + json.dumps(payload, indent=2)[:1500]
            )
        return best

    def to_dataframe(self, payload, screen_id: str, as_of_date: str | None = None) -> pd.DataFrame:
        df = pd.json_normalize(self.find_records(payload))
        # Route through the same normaliser so CSV and API paths produce identical schemas.
        tmp = Path(f".__tt_{screen_id}.csv")
        try:
            df.to_csv(tmp, index=False)
            return load_screen_csv(tmp, screen_id=screen_id, as_of_date=as_of_date)
        finally:
            tmp.unlink(missing_ok=True)

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Normalise Tickertape screen exports")
    ap.add_argument("universe_dir", help="Directory containing S1_*.csv .. S5_*.csv")
    ap.add_argument("--out", default="data/universe/combined_universe.parquet")
    args = ap.parse_args()

    uni = load_all_screens(args.universe_dir)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    uni.to_parquet(args.out, index=False)
    print(f"\n{len(uni)} unique names -> {args.out}")
    print(uni["n_screens_hit"].value_counts().sort_index().to_string())