"""Phase 3 — dedup, entity linking, event tagging and the veto list.

- Near-duplicate detection: normalised-title token-shingle Jaccard (Indian
  financial media syndicates the same PTI wire heavily; unweighted counts would
  be dominated by copies).
- Entity linking: headline -> NSE symbol via an alias table built from the
  universe, with negative matching for ambiguous short names.
- Event tagging: rule-based taxonomy into a fixed set of event types.
- Veto list: fraud / probe / auditor exit / default / SEBI action / pledge
  invocation -> hard portfolio exclusion, a circuit breaker not a feature.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")

EVENT_RULES = {
    "results": ["result", "q1", "q2", "q3", "q4", "profit", "net profit", "earnings", "pat"],
    "guidance": ["guidance", "outlook", "forecast"],
    "order_win": ["order win", "bags order", "wins order", "contract", "bags contract", "loi"],
    "capex": ["capex", "expansion", "new plant", "capacity"],
    "mna": ["acquire", "acquisition", "merger", "stake buy", "takeover"],
    "rating_change": ["upgrade", "downgrade", "rating", "target price", "reiterate"],
    "analyst_action": ["buy call", "sell call", "brokerage", "initiates coverage"],
    "promoter_pledge": ["pledge", "pledged shares"],
    "block_deal": ["block deal", "bulk deal", "stake sale"],
    "regulatory": ["sebi", "rbi", "cci", "penalty", "show cause", "notice"],
    "litigation": ["lawsuit", "court", "tribunal", "nclt", "arbitration"],
    "fraud_probe": ["fraud", "forensic audit", "cbi probe", "sebi probe", "ed raid",
                    "enforcement directorate", "money laundering", "income tax raid"],
    "auditor_exit": ["auditor resign", "auditor quits", "resignation of auditor"],
    "default": ["default", "insolvency", "bankruptcy", "npa", "loan default"],
    "management_exit": ["ceo resign", "cfo resign", "md resign", "steps down"],
}

# Any of these -> hard veto (exclude from portfolio for N days). Kept narrow so
# the circuit breaker fires on genuine blow-up risk, not routine SEBI/RBI news;
# "regulatory" is a feature, not a veto (finer SEBI-action rules are a TODO).
VETO_EVENTS = {"fraud_probe", "auditor_exit", "default"}


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def normalise_title(title: str) -> str:
    return " ".join(_tokens(title))


def _shingles(tokens: list[str], k: int = 3) -> set[str]:
    if len(tokens) < k:
        return {" ".join(tokens)}
    return {" ".join(tokens[i:i + k]) for i in range(len(tokens) - k + 1)}


def dedupe(articles: list, thresh: float = 0.6) -> tuple[list, int]:
    """Drop near-duplicates (Jaccard of title 3-shingles >= thresh). Returns
    (kept, n_removed). O(n·buckets); bucketed by first token to stay cheap."""
    kept, removed = [], 0
    buckets: dict[str, list[set]] = {}
    for a in sorted(articles, key=lambda x: x.published_at):
        toks = _tokens(a.title)
        sh = _shingles(toks)
        key = toks[0] if toks else ""
        dup = False
        for prev in buckets.get(key, []):
            inter = len(sh & prev)
            union = len(sh | prev) or 1
            if inter / union >= thresh:
                dup = True
                break
        if dup:
            removed += 1
            continue
        buckets.setdefault(key, []).append(sh)
        kept.append(a)
    return kept, removed


@dataclass
class AliasTable:
    """company/symbol -> nse_symbol, with a stop-set of ambiguous short tokens."""
    by_name: dict
    by_symbol: dict
    ambiguous: set

    @classmethod
    def from_universe(cls, uni) -> "AliasTable":
        by_name, by_symbol = {}, {}
        for _, r in uni.iterrows():
            sym = str(r["nse_symbol"]).upper()
            by_symbol[sym] = sym
            name = re.sub(r"\b(ltd|limited|india|industries|corporation|corp|co)\b", "",
                          str(r.get("company_name", "")).lower()).strip()
            if len(name) >= 4:
                by_name[name] = sym
        # short/common tokens that would false-match
        ambiguous = {"india", "bank", "power", "steel", "auto", "life", "tata", "cement"}
        return cls(by_name, by_symbol, ambiguous)

    def link(self, article) -> tuple[str | None, float]:
        """Return (nse_symbol, confidence). Per-company Google queries already
        carry the symbol; market-wide feeds are matched on title."""
        if article.symbol and article.symbol in self.by_symbol:
            return article.symbol, 1.0
        title = article.title.lower()
        toks = set(_tokens(title))
        # explicit symbol token in title
        for sym in self.by_symbol:
            if sym.lower() in toks and sym.lower() not in self.ambiguous:
                return sym, 0.8
        # company-name substring
        for name, sym in self.by_name.items():
            if name in title and name not in self.ambiguous:
                return sym, 0.7
        return None, 0.0


def tag_events(title: str, summary: str = "") -> list[str]:
    text = f"{title} {summary}".lower()
    tags = [ev for ev, kws in EVENT_RULES.items() if any(k in text for k in kws)]
    return tags or ["other"]


def is_veto(tags: list[str]) -> bool:
    return any(t in VETO_EVENTS for t in tags)
