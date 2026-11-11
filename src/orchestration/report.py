"""Phase 8 — static HTML dashboard + daily brief (no web server needed)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.orchestration.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "data" / "reports"
DASHBOARD = REPORTS / "dashboard.html"

_CSS = """body{font-family:system-ui,-apple-system,sans-serif;margin:0;padding:2rem;
background:#0f172a;color:#e2e8f0;max-width:1200px;margin:0 auto}
h1{font-size:1.6rem;margin:0 0 .25rem} h2{font-size:1.1rem;margin:2rem 0 .5rem;
color:#94a3b8;text-transform:uppercase;letter-spacing:.05em}
.sub{color:#64748b;font-size:.9rem;margin-bottom:1.5rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:1rem}
.card{background:#1e293b;border-radius:8px;padding:1rem;border:1px solid #334155}
.card .l{color:#94a3b8;font-size:.75rem;text-transform:uppercase}
.card .v{font-size:1.5rem;font-weight:600;margin-top:.25rem}
.good{color:#4ade80}.bad{color:#f87171}.warn{color:#fbbf24}
table{border-collapse:collapse;width:100%;margin:.5rem 0;font-size:.85rem}
th,td{border-bottom:1px solid #334155;padding:.5rem;text-align:left}
th{color:#94a3b8;font-weight:500} .pill{display:inline-block;padding:.15rem .5rem;
border-radius:999px;font-size:.75rem;background:#334155}
.alert{background:#7f1d1d;border-left:4px solid #ef4444;padding:.75rem 1rem;
border-radius:4px;margin:.5rem 0}"""


def _card(label, value, cls=""):
    return f'<div class="card"><div class="l">{label}</div><div class="v {cls}">{value}</div></div>'


def build_dashboard(gates: dict, health: dict, book=None, perf: dict | None = None) -> Path:
    cards = []
    for phase, ok in gates.items():
        cards.append(_card(phase, "PASS" if ok else "FAIL", "good" if ok else "bad"))
    gate_html = f'<div class="grid">{"".join(cards)}</div>'

    perf_html = ""
    if perf:
        pc = [_card("CAGR", f"{perf.get('cagr', 0):.1%}"),
              _card("Sharpe", f"{perf.get('sharpe', 0):.2f}"),
              _card("Max DD", f"{perf.get('max_dd', 0):.1%}",
                    "bad" if perf.get("max_dd", 0) < -0.25 else "good"),
              _card("Win rate", f"{perf.get('win_rate', 0):.0%}")]
        perf_html = f'<h2>Backtest (net of costs)</h2><div class="grid">{"".join(pc)}</div>'

    book_html = ""
    if book is not None and getattr(book, "n_positions", 0):
        rows = "".join(
            f"<tr><td>{r['symbol']}</td><td><span class='pill'>{r['sleeves']}</span></td>"
            f"<td>{int(r['shares'])}</td><td>{r['price']:.2f}</td>"
            f"<td>{r['value_inr']:,.0f}</td><td>{r['weight_actual']:.1%}</td>"
            f"<td>{r['stop_price']:.2f}</td></tr>"
            for _, r in book.holdings.iterrows())
        book_html = (f"<h2>Current target book ({book.n_positions} names, "
                     f"cash floor {book.cash_floor:.0%})</h2>"
                     f"<table><tr><th>symbol</th><th>sleeves</th><th>shares</th><th>price</th>"
                     f"<th>value</th><th>weight</th><th>stop</th></tr>{rows}</table>")

    f = health.get("freshness", {})
    alerts = []
    if f.get("stale"):
        alerts.append(f"Price data is STALE ({f.get('price_age_days')}d old)")
    deg = health.get("degradation", {})
    if deg.get("triggered"):
        alerts.append(f"DEGRADATION: {'; '.join(deg['triggers'])} → {deg['action']}")
    alert_html = "".join(f'<div class="alert">{a}</div>' for a in alerts) or \
        '<p class="sub">No alerts.</p>'

    drift = health.get("drift")
    drift_html = ""
    if drift is not None and len(drift):
        rows = "".join(f"<tr><td>{r['feature']}</td><td>{r['psi']:.3f}</td></tr>"
                       for _, r in drift.head(8).iterrows())
        drift_html = f"<h2>Feature drift (PSI, alert &gt;0.25)</h2><table><tr><th>feature</th><th>PSI</th></tr>{rows}</table>"

    html = f"""<!doctype html><meta charset="utf-8"><title>Swing System Dashboard</title>
<style>{_CSS}</style>
<h1>Indian Equity Swing System</h1>
<div class="sub">Generated {date.today().isoformat()} · paper trading · no live orders</div>
<h2>Phase gates</h2>{gate_html}
{perf_html}
<h2>Alerts</h2>{alert_html}
{book_html}
{drift_html}
<h2>Data freshness</h2>
<table><tr><th>series</th><th>last</th><th>age (days)</th></tr>
<tr><td>prices</td><td>{f.get('last_price')}</td><td>{f.get('price_age_days')}</td></tr>
<tr><td>features</td><td>{f.get('last_feature')}</td><td>{f.get('feature_age_days')}</td></tr>
<tr><td>news</td><td>{f.get('last_news')}</td><td>{f.get('news_age_days')}</td></tr></table>
<p class="sub">Survivorship-biased universe; all backtest figures are upper bounds.
Nothing here is investment advice.</p>"""
    DASHBOARD.parent.mkdir(parents=True, exist_ok=True)
    DASHBOARD.write_text(html, encoding="utf-8")
    return DASHBOARD


def daily_brief() -> Path:
    """Morning brief: veto check, stop breaches, positions."""
    from src.execution.paper_broker import PaperBroker
    from src.execution.phase7 import _news_veto
    veto = _news_veto()
    holdings = PaperBroker().holdings()
    p = REPORTS / f"brief_{date.today().isoformat()}.md"
    L = [f"# Daily brief — {date.today().isoformat()}\n",
         f"- News-vetoed symbols (90d): **{len(veto)}**"
         + (f" — {', '.join(sorted(veto)[:15])}" if veto else ""),
         f"- Open paper positions: {len(holdings)}\n",
         "Act only on a news-veto hit or a stop breach. Those are the only two things "
         "that should make you trade mid-month."]
    if len(holdings):
        breach = [s for s in holdings["symbol"] if s in veto]
        if breach:
            L.append(f"\n**VETO BREACH in the book: {breach} — exit these.**")
    p.write_text("\n".join(L), encoding="utf-8")
    return p
