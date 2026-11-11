"""Phase 3 NLP unit tests — offline (no network, no model download)."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from src.news import nlp, sentiment


def _art(symbol, title, dt="2026-01-01"):
    from src.news.sources import Article
    return Article(symbol=symbol, title=title, link="", origin="google_news",
                   published_at=datetime.fromisoformat(dt).replace(tzinfo=timezone.utc),
                   source="x")


def test_dedupe_removes_near_duplicates():
    arts = [_art("A", "Reliance posts record quarterly profit beats estimates"),
            _art("A", "Reliance posts record quarterly profit, beats estimates"),
            _art("A", "Completely different unrelated headline about weather")]
    kept, removed = nlp.dedupe(arts, thresh=0.6)
    assert removed == 1 and len(kept) == 2


def test_event_tagging_and_veto():
    assert "results" in nlp.tag_events("Company Q3 net profit rises 20%")
    assert "fraud_probe" in nlp.tag_events("SEBI opens fraud probe into company")
    assert nlp.is_veto(nlp.tag_events("Auditor resigns citing fraud probe"))
    assert not nlp.is_veto(nlp.tag_events("Company wins large order"))


def test_regulatory_is_not_a_veto():
    # routine SEBI/RBI mention must not trip the circuit breaker
    assert not nlp.is_veto(nlp.tag_events("RBI issues new notice on lending norms"))


def test_entity_link_prefers_query_symbol():
    uni = pd.DataFrame({"nse_symbol": ["RELIANCE"], "company_name": ["Reliance Industries Ltd"]})
    alias = nlp.AliasTable.from_universe(uni)
    sym, conf = alias.link(_art("RELIANCE", "Some headline"))
    assert sym == "RELIANCE" and conf == 1.0


def test_lexicon_sentiment_sign():
    s = sentiment.Sentiment()  # lexicon backend, no model load
    assert s.score(["record profit surge gain"])[0] > 0
    assert s.score(["fraud probe default loss"])[0] < 0
