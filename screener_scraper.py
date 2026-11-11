"""
screener.in query runner.

screener.in renders results server-side as an HTML table, which makes it far more
automatable than Tickertape -- and its query language expresses filters Tickertape's
UI does not (EV/EBITDA, YoY quarterly growth, promoter holding change).

Terms of use
------------
screener.in's terms restrict automated collection. This module is written for
low-volume personal research: it identifies itself honestly, caches every response,
sleeps between requests, and backs off hard on 429/403. Do not raise the request rate,
do not rotate IPs, and do not redistribute the output. If you get blocked, that is the
site telling you to stop -- stop.

Query language
--------------
Ratio names are exact strings and DO change between releases. Do not guess them.
Build the query in screener.in's own UI with its autocomplete, confirm it returns what
you expect, then paste the text into config/screener_queries.yaml.

Examples that have historically worked:

    Market Capitalization > 3000 AND
    Return on capital employed > 14 AND
    Debt to equity < 0.75 AND
    Pledged percentage < 5

    YOY Quarterly profit growth > 15 AND
    YOY Quarterly sales growth > 10 AND
    Market Capitalization > 1000

Usage
-----
    from ingest.screener_scraper import ScreenerClient

    with ScreenerClient(cache_dir="data/cache/screener") as c:
        df = c.run_query(
            "Market Capitalization > 3000 AND Return on capital employed > 14",
            screen_id="S2",
        )
"""

from __future__ import annotations

import hashlib
import logging
import random
import re
import time
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd

log = logging.getLogger(__name__)

BASE = "https://www.screener.in"
RAW_SCREEN_PATH = "/screen/raw/"

DEFAULT_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)

# Substrings that mean "you are looking at an auth wall, not results".
AUTH_WALL_MARKERS = (
    "/register/",
    "csrfmiddlewaretoken",
    "Create a free account",
    "id_password",
    "Login to Screener",
)


class ScreenerAuthRequired(RuntimeError):
    """Raised when /screen/raw/ bounces to login or register."""


@dataclass
class RateLimit:
    """Conservative by default. 10 req/min is polite; do not increase it."""
    requests_per_min: int = 10
    jitter_s: float = 1.5
    _last: float = 0.0

    def wait(self) -> None:
        min_gap = 60.0 / max(self.requests_per_min, 1)
        elapsed = time.monotonic() - self._last
        if elapsed < min_gap:
            time.sleep(min_gap - elapsed)
        time.sleep(random.uniform(0, self.jitter_s))
        self._last = time.monotonic()


class ScreenerClient:
    def __init__(
        self,
        cache_dir: str | Path = "data/cache/screener",
        user_agent: str = DEFAULT_UA,
        requests_per_min: int = 10,
        cache_ttl_hours: int = 20,
        timeout: int = 30,
        session_cookie: str | None = None,
    ):
        import httpx

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl_s = cache_ttl_hours * 3600
        self.rate = RateLimit(requests_per_min=requests_per_min)

        if not session_cookie:
            log.warning(
                "No session_cookie supplied. /screen/raw/ requires a logged-in session; "
                "call login() or pass session_cookie, or every query will return nothing."
            )
        cookies = {}
        if session_cookie:
            # Optional: paste the `sessionid` cookie from your logged-in browser to
            # lift the anonymous result cap. Never commit this to the repo.
            cookies["sessionid"] = session_cookie

        self._client = httpx.Client(
            base_url=BASE,
            headers={
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "en-IN,en;q=0.9",
            },
            cookies=cookies,
            timeout=timeout,
            follow_redirects=True,
        )

    # ---------------------------------------------------------------- caching

    def _cache_path(self, url: str) -> Path:
        h = hashlib.sha256(url.encode()).hexdigest()[:20]
        return self.cache_dir / f"{h}.html"

    @staticmethod
    def _is_auth_wall(html: str) -> bool:
        head = html[:8000]
        return sum(m in head for m in AUTH_WALL_MARKERS) >= 2

    def _cached(self, url: str) -> str | None:
        p = self._cache_path(url)
        if not p.exists() or (time.time() - p.stat().st_mtime) >= self.cache_ttl_s:
            return None
        html = p.read_text(encoding="utf-8", errors="replace")
        if self._is_auth_wall(html):
            # Self-healing: an earlier unauthenticated run cached a login page.
            # Serving it would fail silently, which is exactly how this bug hid.
            log.warning("Discarding poisoned cache entry (login page) for %s", url)
            p.unlink(missing_ok=True)
            return None
        log.debug("cache hit %s", url)
        return html

    def purge_cache(self) -> int:
        n = 0
        for f in self.cache_dir.glob("*.html"):
            f.unlink(missing_ok=True)
            n += 1
        log.info("Purged %d cached responses", n)
        return n

    # ---------------------------------------------------------------- fetch

    def _get(self, path: str, params: dict, max_retries: int = 3) -> str:
        url = f"{path}?{urlencode(params)}"
        cached = self._cached(url)
        if cached is not None:
            return cached

        backoff = 20.0
        for attempt in range(1, max_retries + 1):
            self.rate.wait()
            # follow_redirects=False: a 302 here means "log in", not "moved".
            # Following it lands on /register/ and returns a perfectly valid 200
            # containing no results -- the silent failure you want to avoid.
            r = self._client.get(path, params=params, follow_redirects=False)

            if r.status_code in (301, 302, 303, 307, 308):
                loc = r.headers.get("location", "")
                if "/login" in loc or "/register" in loc:
                    raise ScreenerAuthRequired(
                        "screener.in redirected to %s -- /screen/raw/ requires a "
                        "logged-in session.\n"
                        "Fix: pass session_cookie=<your sessionid> (see module docstring), "
                        "or call client.login(email, password)." % loc
                    )
                raise RuntimeError(f"Unexpected redirect to {loc}")

            if r.status_code == 200:
                if self._is_auth_wall(r.text):
                    raise ScreenerAuthRequired(
                        "screener.in served a login/register page instead of results. "
                        "Your session is missing or expired."
                    )
                self._cache_path(url).write_text(r.text, encoding="utf-8")
                return r.text

            if r.status_code in (429, 503):
                log.warning("screener.in %d (attempt %d/%d) -- backing off %.0fs",
                            r.status_code, attempt, max_retries, backoff)
                time.sleep(backoff)
                backoff *= 3
                continue

            if r.status_code == 403:
                raise PermissionError(
                    "screener.in returned 403. You are being blocked. Stop the job, "
                    "wait several hours, and lower requests_per_min. Do not work around this."
                )
            r.raise_for_status()

        raise RuntimeError(f"screener.in did not respond after {max_retries} attempts: {url}")

    # ---------------------------------------------------------------- auth

    def is_authenticated(self) -> bool:
        """Cheap check: does /screen/raw/ serve us results rather than a redirect?"""
        self.rate.wait()
        r = self._client.get(RAW_SCREEN_PATH, params={"query": "Market Capitalization > 100000"},
                             follow_redirects=False)
        if r.status_code in (301, 302, 303, 307, 308):
            return False
        return r.status_code == 200 and not self._is_auth_wall(r.text)

    def login(self, email: str, password: str) -> None:
        """
        Log in with your own screener.in credentials.

        Prefer `session_cookie` instead where you can -- it avoids keeping a plaintext
        password on disk. Use this only if you need fully unattended runs, and load the
        credentials from .env, never from source.
        """
        self.rate.wait()
        self._client.get("/login/", follow_redirects=True)
        csrf = self._client.cookies.get("csrftoken")
        if not csrf:
            raise RuntimeError("Could not obtain CSRF token from screener.in/login/")

        self.rate.wait()
        r = self._client.post(
            "/login/",
            data={"username": email, "password": password, "csrfmiddlewaretoken": csrf},
            headers={"Referer": f"{BASE}/login/", "Origin": BASE},
            follow_redirects=True,
        )
        if not self._client.cookies.get("sessionid"):
            raise ScreenerAuthRequired(
                "Login failed (no sessionid cookie returned, status %d). Check the "
                "credentials, and confirm the account does not require a captcha or "
                "email verification step -- if it does, use session_cookie instead."
                % r.status_code
            )
        log.info("screener.in login OK")

    # ---------------------------------------------------------------- parse

    @staticmethod
    def _parse_table(html: str) -> pd.DataFrame:
        """
        Extract the results table. Parsed generically rather than against fixed column
        names, because screener.in lets you configure which columns a screen returns.
        """
        try:
            tables = pd.read_html(StringIO(html))
        except ValueError:
            return pd.DataFrame()
        if not tables:
            return pd.DataFrame()

        df = max(tables, key=len)

        # Flatten MultiIndex headers if column config produced them.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [" ".join(str(x) for x in c if "Unnamed" not in str(x)).strip()
                          for c in df.columns]

        # screener.in headers arrive with non-breaking spaces and doubled
        # spaces ("Mar Cap\xa0\xa0Rs.Cr."). Collapse them so column names are
        # stable and sluggable downstream.
        df.columns = [re.sub(r"\s+", " ", str(c).replace("\xa0", " ")).strip()
                      for c in df.columns]

        # Drop the repeated header rows and the trailing "Median" / summary row.
        if "Name" in df.columns:
            df = df[df["Name"].notna()]
            df = df[~df["Name"].astype(str).str.strip().str.lower().isin(
                {"name", "median:", "median"})]
            df = df[~df["Name"].astype(str).str.contains("S.No", na=False)]

        df = df.loc[:, ~df.columns.astype(str).str.match(r"^(Unnamed|S\.?No\.?)", na=False)]
        return df.reset_index(drop=True)

    @staticmethod
    def _extract_symbols(html: str) -> dict[str, str]:
        """
        Map company name -> screener code from the result links.

        screener.in links to /company/<CODE>/ where CODE is the NSE symbol for
        NSE-listed companies and the numeric BSE scrip code otherwise. The two
        are separated downstream by _classify_code; a numeric BSE code cannot
        join to IIFL NSE OHLCV and must be resolved against the instrument
        master (Phase 1) or dropped as untradeable.
        """
        out = {}
        for m in re.finditer(
            r'<a[^>]+href="/company/([^/"]+)/[^"]*"[^>]*>\s*([^<]+?)\s*</a>', html
        ):
            code, name = m.group(1).strip(), m.group(2).strip()
            if name:
                out[name] = code
        return out

    @staticmethod
    def _classify_code(code: str | None) -> tuple[str | None, str | None]:
        """(nse_symbol, bse_code): a purely numeric screener code is a BSE scrip
        code; anything containing a letter is an NSE trading symbol."""
        if not code or (isinstance(code, float) and pd.isna(code)):
            return None, None
        code = str(code).strip()
        if not code:
            return None, None
        return (None, code) if code.isdigit() else (code, None)

    @staticmethod
    def _slug(name: str) -> str:
        """screener column label -> snake_case token (for snapshot_* features)."""
        s = str(name).strip().lower().replace("%", "pct").replace("/", " ")
        return re.sub(r"[^a-z0-9]+", "_", s).strip("_")

    def _normalise_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reshape a raw screener results frame to the spec CSV contract:
        nse_symbol, bse_code, company_name, listing, sector, industry,
        market_cap_cr + every other numeric column kept as snapshot_*."""
        df = df.copy()
        if "Name" in df.columns:
            df = df.rename(columns={"Name": "company_name"})

        # Canonical market cap, pulled out of "Mar Cap Rs.Cr." then removed from
        # the snapshot block so it is not duplicated.
        mc_col = next((c for c in df.columns if re.search(r"mar\s*cap", str(c), re.I)), None)
        if mc_col:
            df["market_cap_cr"] = pd.to_numeric(
                df[mc_col].astype(str).str.replace(",", "", regex=False), errors="coerce")
            df = df.drop(columns=[mc_col])
        else:
            df["market_cap_cr"] = pd.NA

        # Tickertape-style fields screener's raw table does not provide; keep the
        # schema stable so all five sleeves' CSVs concatenate.
        for col in ("sector", "industry"):
            if col not in df.columns:
                df[col] = pd.NA

        df["listing"] = df["nse_symbol"].notna().map({True: "NSE", False: "BSE"})

        reserved = {"company_name", "nse_symbol", "bse_code", "sector",
                    "industry", "market_cap_cr", "listing"}
        df = df.rename(columns={c: f"snapshot_{self._slug(c)}"
                                for c in df.columns if c not in reserved})
        for c in [c for c in df.columns if c.startswith("snapshot_")]:
            df[c] = pd.to_numeric(
                df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")

        lead = [c for c in ("nse_symbol", "bse_code", "company_name", "listing",
                            "sector", "industry", "market_cap_cr") if c in df.columns]
        rest = [c for c in df.columns if c not in lead]
        return df[lead + rest]

    # ---------------------------------------------------------------- public

    def run_query(
        self,
        query: str,
        screen_id: str,
        max_pages: int = 20,
        sort_by: str = "",
        order: str = "desc",
    ) -> pd.DataFrame:
        """
        Run a screener.in raw query and return all pages as one DataFrame.

        Stops when a page returns no rows or when rows stop being new -- screener.in
        serves the last page repeatedly rather than 404ing past the end.
        """
        query = " ".join(query.split())
        frames: list[pd.DataFrame] = []
        seen: set[str] = set()

        for page in range(1, max_pages + 1):
            html = self._get(
                RAW_SCREEN_PATH,
                {"sort": sort_by, "order": order, "query": query, "page": page},
            )
            df = self._parse_table(html)
            if df.empty:
                break

            symbol_map = self._extract_symbols(html)
            if "Name" in df.columns:
                codes = df["Name"].astype(str).str.strip().map(symbol_map)
                classified = codes.map(self._classify_code)
                df["nse_symbol"] = [c[0] for c in classified]
                df["bse_code"] = [c[1] for c in classified]
                # De-dup key is the code, whichever exchange it came from, so BSE
                # names still count as "new" and the last-page loop terminates.
                new = set(codes.dropna()) - seen
                if not new:
                    log.debug("page %d returned no new names -- stopping", page)
                    break
                seen |= new

            frames.append(df)
            log.info("screener.in %s page %d: %d rows (total %d)",
                     screen_id, page, len(df), len(seen) or sum(len(f) for f in frames))

        if not frames:
            log.warning("screener.in returned nothing for %s. Check the ratio names in "
                        "your query against the site's autocomplete.", screen_id)
            return pd.DataFrame()

        out = pd.concat(frames, ignore_index=True)

        # De-duplicate on the exchange-agnostic code (NSE symbol or BSE scrip).
        if "nse_symbol" in out.columns or "bse_code" in out.columns:
            key = out.get("nse_symbol")
            if "bse_code" in out.columns:
                key = key.fillna(out["bse_code"]) if key is not None else out["bse_code"]
            out = out.assign(_key=key).dropna(subset=["_key"]) \
                     .drop_duplicates(subset="_key").drop(columns="_key")

        out = self._normalise_output(out)

        n_bse = int(out["nse_symbol"].isna().sum()) if "nse_symbol" in out.columns else 0
        if n_bse:
            log.warning(
                "%s: %d/%d names are BSE-only (numeric scrip code, no NSE symbol). "
                "They cannot join IIFL NSE OHLCV as-is -- resolve via the instrument "
                "master or drop as untradeable in Phase 1.", screen_id, n_bse, len(out))

        out["screen_id"] = screen_id
        out["as_of_date"] = pd.Timestamp.today().normalize().date().isoformat()
        out["source"] = "screener.in"
        out["query"] = query
        return out.reset_index(drop=True)

    def run_queries(self, queries: dict[str, str], **kw) -> dict[str, pd.DataFrame]:
        """queries: {"S3": "...", "S5": "..."} -> {"S3": df, "S5": df}"""
        return {sid: self.run_query(q, screen_id=sid, **kw) for sid, q in queries.items()}

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# Fallback queries if config/screener_queries.yaml is missing. The full set of
# five sleeves lives in that YAML; these two are the ones validated to return
# rows. VALIDATE EVERY RATIO NAME IN THE SCREENER.IN UI BEFORE TRUSTING THESE.
DEFAULT_QUERIES = {
    "S3": (
        "Market Capitalization > 1000 AND "
        "YOY Quarterly profit growth > 15 AND "
        "YOY Quarterly profit growth < 300 AND "
        "YOY Quarterly sales growth > 10 AND "
        "Debt to equity < 1.5"
    ),
    "S5": (
        "Market Capitalization > 1000 AND "
        "Price to Earning > 0 AND "
        "Price to Earning < 25 AND "
        "Price to book value < 3 AND "
        "Debt to equity < 1 AND "
        "Promoter holding > 40 AND "
        "Pledged percentage < 5"
    ),
}

QUERIES_YAML = Path(__file__).with_name("config") / "screener_queries.yaml"


def load_queries(path: Path | None = None) -> dict[str, str]:
    """Load per-sleeve queries from config/screener_queries.yaml (key `screens`
    or a flat mapping). Falls back to DEFAULT_QUERIES if the file is absent.
    Whitespace/newlines in block scalars are collapsed to single spaces."""
    path = path or QUERIES_YAML
    if not path.is_file():
        log.warning("No %s — using built-in DEFAULT_QUERIES (S3, S5 only).", path)
        return dict(DEFAULT_QUERIES)
    try:
        import yaml
    except ImportError:
        log.warning("pyyaml not installed — using DEFAULT_QUERIES.")
        return dict(DEFAULT_QUERIES)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = data.get("screens", data) if isinstance(data, dict) else {}
    return {sid: " ".join(str(q).split()) for sid, q in raw.items() if q and str(q).strip()}


if __name__ == "__main__":
    import argparse
    import os

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    ap = argparse.ArgumentParser(description="Run screener.in queries")
    ap.add_argument("--out-dir", default="data/universe")
    ap.add_argument("--rpm", type=int, default=10, help="requests/min (keep this low)")
    ap.add_argument("--session-cookie", default=os.getenv("SCREENER_SESSIONID"),
                    help="sessionid cookie from your logged-in browser (preferred)")
    ap.add_argument("--email", default=os.getenv("SCREENER_EMAIL"))
    ap.add_argument("--password", default=os.getenv("SCREENER_PASSWORD"))
    ap.add_argument("--purge-cache", action="store_true",
                    help="delete cached responses before running")
    ap.add_argument("--screens", default="",
                    help="comma-separated sleeve ids to run (e.g. S1,S2,S4); "
                         "default = all in config/screener_queries.yaml")
    args = ap.parse_args()

    # Load .env if present so credentials never live in source or shell history.
    try:
        from dotenv import load_dotenv

        load_dotenv()
        args.session_cookie = args.session_cookie or os.getenv("SCREENER_SESSIONID")
        args.email = args.email or os.getenv("SCREENER_EMAIL")
        args.password = args.password or os.getenv("SCREENER_PASSWORD")
    except ImportError:
        pass

    if not args.session_cookie and not (args.email and args.password):
        raise SystemExit(
            "screener.in requires a logged-in session.\n\n"
            "Preferred (no password stored anywhere):\n"
            "  1. Log in at screener.in in Chrome\n"
            "  2. F12 -> Application -> Cookies -> https://www.screener.in\n"
            "  3. Copy the value of 'sessionid'\n"
            "  4. Put SCREENER_SESSIONID=<value> in your .env\n\n"
            "Alternative: set SCREENER_EMAIL and SCREENER_PASSWORD in .env."
        )

    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    stamp = pd.Timestamp.today().strftime("%Y-%m-%d")

    with ScreenerClient(requests_per_min=args.rpm,
                        session_cookie=args.session_cookie) as c:
        if args.purge_cache:
            c.purge_cache()

        if not args.session_cookie:
            c.login(args.email, args.password)

        if not c.is_authenticated():
            raise SystemExit(
                "Authentication check failed. If you used a sessionid cookie it has "
                "probably expired -- re-copy it from the browser. Cookies typically "
                "last a couple of weeks, which matches your monthly re-screen cadence."
            )
        log.info("Authenticated OK")

        queries = load_queries()
        if args.screens:
            wanted = {s.strip().upper() for s in args.screens.split(",") if s.strip()}
            missing = wanted - set(queries)
            if missing:
                raise SystemExit(f"Requested screens not in config: {sorted(missing)}. "
                                 f"Available: {sorted(queries)}")
            queries = {sid: queries[sid] for sid in queries if sid in wanted}
        log.info("Running screens: %s", ", ".join(queries))

        failures = []
        for sid, q in queries.items():
            try:
                df = c.run_query(q, screen_id=sid)
            except ScreenerAuthRequired as e:
                raise SystemExit(str(e))
            if df.empty:
                failures.append(sid)
                print(f"{sid}: 0 results -- the query ran but matched nothing. "
                      f"Verify every ratio name against screener.in's autocomplete.")
                continue
            path = outdir / f"{sid}_screener_{stamp}.csv"
            df.to_csv(path, index=False)
            print(f"{sid}: {len(df)} names -> {path}")

        if failures:
            print(f"\nEmpty results for {failures}. Paste the query into screener.in's "
                  f"own search box -- if it errors there, a ratio name is wrong; if it "
                  f"returns rows there but not here, open an issue with the raw HTML.")