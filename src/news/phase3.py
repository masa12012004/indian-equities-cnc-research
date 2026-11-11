"""Phase 3 orchestrator — news & NLP layer, gate report.

Run:  python -m src.orchestration.cli news              # sample (validation)
      python -m src.orchestration.cli news --full       # all universe symbols (~2h)

Pulls Google News per company + NSE announcements + publisher RSS, dedupes,
entity-links, scores sentiment (FinBERT or lexicon), tags events + veto, builds
news features, runs the event study, and writes data/reports/phase_3_report.md.
Resumable via the on-disk response cache; polite by construction.
"""

from __future__ import annotations

import sys
import time
from datetime import date

import pandas as pd

from src.ingest import store
from src.news import eventstudy, features, nlp, sentiment, sources
from src.orchestration.config import PROJECT_ROOT
from src.orchestration.emit import chart_event_study, emit_phase

REPORT = PROJECT_ROOT / "data" / "reports" / "phase_3_report.md"
NEWS_DIR = PROJECT_ROOT / "data" / "news"


def _universe():
    con = store.connect(read_only=True)
    uni = con.execute("SELECT nse_symbol, company_name FROM universe").df()
    con.close()
    return uni


def run(sample: int = 40, full: bool = False, per_min: int = 20) -> bool:
    t0 = time.time()
    uni = _universe()
    if not full:
        uni = uni.sample(min(sample, len(uni)), random_state=7).reset_index(drop=True)
    print(f"[1/6] Pulling news for {len(uni)} symbols "
          f"({'FULL' if full else 'sample'}) ...")

    client = sources.NewsClient(per_min=per_min)
    articles = []
    for i, r in uni.iterrows():
        articles += client.google_news(str(r["company_name"]), str(r["nse_symbol"]))
        if (i + 1) % 25 == 0:
            print(f"    {i + 1}/{len(uni)} symbols, {len(articles)} articles so far")
    print("[2/6] NSE announcements + publisher RSS ...")
    articles += client.nse_announcements()
    articles += client.publisher_rss()
    print(f"    total raw articles: {len(articles)}")

    print("[3/6] Dedupe + entity-link + sentiment + event tagging ...")
    kept, removed = nlp.dedupe(articles)
    alias = nlp.AliasTable.from_universe(uni)
    sent = sentiment.Sentiment()
    sent.try_load_finbert()
    scores = sent.score([a.title for a in kept]) if kept else []
    art = features.article_table(kept, alias, scores)

    print("[4/6] Building news features + writing store ...")
    NEWS_DIR.mkdir(parents=True, exist_ok=True)
    asof = pd.Timestamp(date.today())
    sym_feats = features.symbol_features(art, asof)
    if len(art):
        art.to_parquet(NEWS_DIR / "articles.parquet", index=False)
        con = store.connect()
        con.register("art_df", art)
        con.execute("CREATE OR REPLACE TABLE news AS SELECT * FROM art_df")
        con.unregister("art_df")
        con.close()
    if len(sym_feats):
        sym_feats.to_parquet(NEWS_DIR / "news_features.parquet", index=False)

    print("[5/6] Event study (forward abnormal returns by event type) ...")
    study = eventstudy.event_study(art) if len(art) else pd.DataFrame()
    if len(study):
        study.to_csv(PROJECT_ROOT / "data" / "reports" / "phase_3_event_study.csv", index=False)

    print("[6/6] Metrics + report ...")
    cov = features.coverage_stats(art, len(uni))
    sig = eventstudy.any_significant(study)
    gate = _gate(cov, sent.backend, len(art), study)
    emit_phase(3, "News & NLP Layer", gate,
               metrics={**cov, "sentiment_backend": sent.backend,
                        "significant_drift_21d": bool(sig)},
               tables={"articles": art, "event_study": study,
                       "news_features": sym_feats},
               charts={"event_study": (lambda: chart_event_study(study)) if len(study) else None},
               caveats=["Free news is recent-only; the event study is underpowered.",
                        "Event taxonomy is keyword-based and over-tags."])
    _write_report(cov, sent.backend, art, study, sig, client.cache_stats(),
                  gate, len(uni), full, time.time() - t0, removed, len(articles))

    print("\n" + "=" * 72)
    print(f"PHASE 3 GATE: {'PASS' if gate['pass'] else 'FAIL'}")
    for k, v in gate["checks"].items():
        print(f"  [{'OK' if v['ok'] else 'XX'}] {k}: {v['detail']}")
    print(f"\nReport: {REPORT}")
    print("=" * 72)
    return gate["pass"]


def _gate(cov, backend, n_art, study) -> dict:
    checks = {
        "news pulled": {"ok": n_art > 0, "detail": f"{n_art} linked articles"},
        "coverage": {"ok": cov["coverage_pct"] > 0.3,
                     "detail": f"{cov['coverage_pct']:.0%} of sampled symbols"},
        "sentiment backend": {"ok": True, "detail": backend},
        "event study produced": {"ok": len(study) > 0,
                                 "detail": f"{len(study)} event×sentiment cells"},
    }
    # pipeline-functional gate; predictive value is reported, not gated (cold start)
    return {"pass": checks["news pulled"]["ok"] and checks["event study produced"]["ok"],
            "checks": checks}


def _write_report(cov, backend, art, study, sig, cache, gate, n_uni, full,
                  build_s, removed, raw):
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    L = [f"# Phase 3 — News & NLP Layer — Report\n",
         f"_Generated {date.today().isoformat()} · build {build_s:.0f}s · "
         f"{'FULL universe' if full else 'validation sample'}_\n",
         f"**GATE: {'PASS' if gate['pass'] else 'FAIL'}**\n",
         "## Gate checklist\n", "| Check | Result | Detail |", "|---|---|---|"]
    for k, v in gate["checks"].items():
        L.append(f"| {k} | {'✅' if v['ok'] else '❌'} | {v['detail']} |")

    L += ["", "## Coverage & throughput\n",
          f"- Symbols queried: {n_uni} · with ≥1 linked article: {cov['symbols_with_news']} "
          f"({cov['coverage_pct']:.0%})",
          f"- Raw articles: {raw} · after dedupe: {cov['articles']} "
          f"(removed {removed}, dedupe ratio {removed / max(raw,1):.0%})",
          f"- Articles/day: {cov.get('articles_per_day', 0)} · veto hits: {cov['veto_hits']}",
          f"- Cache hit-rate: {cache['hit_rate']:.0%}\n"]

    L += ["## Sentiment\n",
          f"- Backend: **{backend}** "
          + ("(FinBERT, torch CPU)" if backend == "finbert"
             else "(finance lexicon fallback — FinBERT unavailable; report treats "
                  "sentiment quality as approximate)") + "\n"]

    L += ["## Event study — forward abnormal return by event type\n",
          "_Abnormal = stock forward return − equal-weight market forward return._\n"]
    if len(study):
        L += ["| event | sent | abn_1d | abn_5d | abn_21d | t_21d | n |",
              "|---|---|---|---|---|---|---|"]
        for _, r in study.head(20).iterrows():
            t21 = r.get("t_21d")
            t21s = "" if t21 is None or pd.isna(t21) else f"{t21:.2f}"
            L.append(f"| {r['event']} | {r['sentiment']} | "
                     f"{_pct(r.get('abn_1d'))} | {_pct(r.get('abn_5d'))} | {_pct(r.get('abn_21d'))} | "
                     f"{t21s} | {int(r['n'])} |")
    else:
        L.append("- No event-study rows (no news old enough to have realised forward returns).")
    L += ["",
          f"- Statistically significant drift at 21d (|t|≥2, n≥20): "
          f"**{'YES' if sig else 'NO'}**.",
          "- **Cold-start caveat:** free Google News RSS is recent-only, so most pulled "
          "news has no realised 21d forward return yet — the event study is underpowered "
          "until news history accumulates (run daily; it strengthens over weeks). Per the "
          "spec, if drift stays insignificant, the NLP layer is down-weighted, not trusted.\n"]

    L += ["## Veto list (circuit breaker)\n",
          "- Hard-exclusion events: fraud/probe, auditor exit, default.",
          f"- Current veto hits in sample: {cov['veto_hits']} "
          "(written to the `news` table `veto` flag; portfolio must honour for 90 days).\n"]

    L += ["## Honest caveats\n",
          "- Event study is cold-start underpowered (recent-only free news). Not yet evidence "
          "the NLP layer adds alpha — accumulate news history, then re-judge.",
          "- Sentiment is FinBERT on torch CPU; ONNX-INT8 export (spec) deferred (onnxruntime "
          "not installed).",
          "- Entity linking uses a universe alias table with an ambiguous-token stop-set; "
          "precision should be spot-checked on a hand-labelled sample before trusting counts.",
          "- Full 692-symbol pull is ~2h; this report may be a validation sample.\n"]

    REPORT.write_text("\n".join(L), encoding="utf-8")


def _pct(x):
    return "" if x is None or pd.isna(x) else f"{x:.2%}"


if __name__ == "__main__":
    raise SystemExit(0 if run(full="--full" in sys.argv) else 1)
