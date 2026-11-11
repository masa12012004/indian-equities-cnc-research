"""Phase 3 — free, timestamped news sources.

Google News RSS (per company), NSE corporate announcements (highest signal /
exact timestamps), and publisher RSS (Moneycontrol/ET/…). All free, no API key.
Every fetch is cached, rate-limited, jittered and backed-off — be a good citizen
or get blocked (spec §370). Timestamps are normalised to IST; available_at =
published_at.

Reality of free news: Google News RSS returns only RECENT items (~last weeks),
so a long historical event study is not possible from a cold start — news
history must be accumulated over time. The Phase 3 gate reports on whatever
dated news is available and states this sample-size limitation honestly.
"""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

import httpx

from src.orchestration.config import PROJECT_ROOT

CACHE_DIR = PROJECT_ROOT / "data" / "news" / "cache"
IST = timezone.utc  # store UTC; display/compare in IST offset handled downstream
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) swing-research/1.0 (personal use)"

PUBLISHER_FEEDS = {
    "moneycontrol": "https://www.moneycontrol.com/rss/latestnews.xml",
    "et_markets": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "business_standard": "https://www.business-standard.com/rss/markets-106.rss",
    "livemint": "https://www.livemint.com/rss/markets",
}


@dataclass
class RateLimit:
    per_min: int = 20
    jitter_s: float = 1.0
    _last: float = 0.0

    def wait(self):
        gap = 60.0 / max(self.per_min, 1)
        dt = time.monotonic() - self._last
        if dt < gap:
            time.sleep(gap - dt)
        time.sleep(random.uniform(0, self.jitter_s))
        self._last = time.monotonic()


@dataclass
class Article:
    symbol: str | None
    title: str
    link: str
    published_at: datetime
    source: str
    summary: str = ""
    origin: str = "google_news"


@dataclass
class NewsClient:
    per_min: int = 20
    cache_ttl_h: int = 20
    rate: RateLimit = field(default_factory=lambda: RateLimit())
    _hits: int = 0
    _miss: int = 0

    def __post_init__(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.rate.per_min = self.per_min
        self._client = httpx.Client(
            headers={"User-Agent": UA, "Accept-Language": "en-IN,en;q=0.9"},
            timeout=20, follow_redirects=True)

    # -------- cached GET with backoff --------
    def _get(self, url: str) -> str | None:
        cp = CACHE_DIR / f"{hashlib.sha256(url.encode()).hexdigest()[:20]}.xml"
        if cp.exists() and time.time() - cp.stat().st_mtime < self.cache_ttl_h * 3600:
            self._hits += 1
            return cp.read_text(encoding="utf-8", errors="replace")
        backoff = 10.0
        for _ in range(3):
            self.rate.wait()
            try:
                r = self._client.get(url)
            except httpx.HTTPError:
                time.sleep(backoff); backoff *= 2; continue
            if r.status_code == 200:
                cp.write_text(r.text, encoding="utf-8")
                self._miss += 1
                return r.text
            if r.status_code in (429, 503):
                time.sleep(backoff); backoff *= 2; continue
            return None
        return None

    # -------- Google News RSS per company --------
    def google_news(self, company: str, symbol: str, extra: str = "") -> list[Article]:
        q = f'"{company}"' + (f" {extra}" if extra else "")
        url = (f"https://news.google.com/rss/search?q={quote_plus(q)}"
               f"&hl=en-IN&gl=IN&ceid=IN:en")
        xml = self._get(url)
        return _parse_feed(xml, symbol=symbol, origin="google_news") if xml else []

    def nse_announcements(self) -> list[Article]:
        # NSE needs a homepage hit first to set cookies
        try:
            self.rate.wait()
            self._client.get("https://www.nseindia.com")
        except httpx.HTTPError:
            pass
        txt = self._get("https://www.nseindia.com/api/corporate-announcements?index=equities")
        out = []
        if not txt:
            return out
        try:
            import json
            for r in json.loads(txt):
                dt = _parse_dt(r.get("an_dt") or r.get("sort_date") or "")
                if not dt:
                    continue
                out.append(Article(symbol=str(r.get("symbol") or "").upper(),
                                   title=str(r.get("desc") or r.get("attchmntText") or "")[:300],
                                   link=str(r.get("attchmntFile") or ""), published_at=dt,
                                   source="NSE", origin="nse_filing"))
        except (ValueError, TypeError):
            pass
        return out

    def publisher_rss(self) -> list[Article]:
        out = []
        for name, url in PUBLISHER_FEEDS.items():
            xml = self._get(url)
            if xml:
                out += _parse_feed(xml, symbol=None, origin=f"pub:{name}")
        return out

    def cache_stats(self) -> dict:
        tot = self._hits + self._miss
        return {"hits": self._hits, "miss": self._miss,
                "hit_rate": self._hits / tot if tot else 0.0}


def _parse_feed(xml: str, symbol: str | None, origin: str) -> list[Article]:
    import feedparser
    d = feedparser.parse(xml)
    out = []
    for e in d.entries:
        dt = _parse_dt(getattr(e, "published", "") or getattr(e, "updated", ""))
        if not dt:
            continue
        title = getattr(e, "title", "").strip()
        src = ""
        if " - " in title and origin == "google_news":
            title, src = title.rsplit(" - ", 1)
        out.append(Article(symbol=symbol, title=title, link=getattr(e, "link", ""),
                           published_at=dt, source=src or origin,
                           summary=getattr(e, "summary", "")[:400], origin=origin))
    return out


def _parse_dt(s: str) -> datetime | None:
    if not s:
        return None
    import email.utils
    try:  # RFC-822 (RSS pubDate)
        t = email.utils.parsedate_to_datetime(s)
        return t.astimezone(timezone.utc) if t.tzinfo else t.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        pass
    for fmt in ("%d-%b-%Y %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d-%b-%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None
