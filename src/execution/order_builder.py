"""Phase 7 — turn a target portfolio + current holdings into an order file.

Produces the BUY/SELL delta (what to sell and why, what to buy and why), an
order CSV, and a human-readable HTML brief carrying the approval token.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.backtest.costs import CostModel
from src.execution.approval import order_token
from src.orchestration.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "data" / "reports"
LIMIT_THROUGH_PCT = 0.002        # place limits ~0.2% through the touch


def build_orders(target: pd.DataFrame, current: pd.DataFrame | None = None) -> pd.DataFrame:
    """target: symbol, shares, price, sleeves, proba, stop_price.
       current: symbol, shares (existing holdings)."""
    cur = (current if current is not None and len(current)
           else pd.DataFrame(columns=["symbol", "shares"]))
    cur = cur.set_index("symbol")["shares"].to_dict() if len(cur) else {}
    rows = []

    for _, r in target.iterrows():
        held = int(cur.get(r["symbol"], 0))
        delta = int(r["shares"]) - held
        if delta == 0:
            continue
        side = "BUY" if delta > 0 else "SELL"
        limit = r["price"] * (1 + LIMIT_THROUGH_PCT) if side == "BUY" \
            else r["price"] * (1 - LIMIT_THROUGH_PCT)
        rows.append({"symbol": r["symbol"], "side": side, "qty": abs(delta),
                     "limit_price": round(limit, 2), "ref_price": round(r["price"], 2),
                     "value_inr": round(abs(delta) * r["price"], 0),
                     "sleeves": r.get("sleeves", ""), "model_prob": round(r.get("proba", 0), 3),
                     "stop_price": round(r.get("stop_price", 0), 2),
                     "reason": f"target {int(r['shares'])} vs held {held}"})

    for sym, held in cur.items():                       # exits
        if held > 0 and sym not in set(target["symbol"]):
            rows.append({"symbol": sym, "side": "SELL", "qty": int(held),
                         "limit_price": None, "ref_price": None,
                         "value_inr": None, "sleeves": "", "model_prob": None,
                         "stop_price": None, "reason": "no longer in target book"})
    return pd.DataFrame(rows)


def write_order_file(orders: pd.DataFrame, asof: date | None = None) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    p = REPORTS / f"orders_{(asof or date.today()).isoformat()}.csv"
    orders.to_csv(p, index=False)
    return p


def write_brief(orders: pd.DataFrame, book, order_file: Path,
                cost_model: CostModel | None = None) -> Path:
    cm = cost_model or CostModel.from_config()
    token = order_token(order_file)
    buys = orders[orders["side"] == "BUY"]
    sells = orders[orders["side"] == "SELL"]
    est_cost = sum(cm.buy_cost(v) for v in buys["value_inr"].fillna(0)) + \
        sum(cm.sell_cost(v) for v in sells["value_inr"].fillna(0))

    def rows(df):
        out = []
        for _, r in df.iterrows():
            out.append(
                f"<tr><td>{r['symbol']}</td><td>{r['side']}</td><td>{r['qty']}</td>"
                f"<td>{r['limit_price'] if pd.notna(r['limit_price']) else 'MKT'}</td>"
                f"<td>{'' if pd.isna(r['value_inr']) else format(r['value_inr'], ',.0f')}</td>"
                f"<td>{r['sleeves']}</td><td>{r['model_prob']}</td>"
                f"<td>{r['stop_price']}</td><td>{r['reason']}</td></tr>")
        return "\n".join(out)

    html = f"""<!doctype html><meta charset="utf-8">
<title>Rebalance brief {order_file.stem}</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;max-width:1100px}}
table{{border-collapse:collapse;width:100%;margin:1rem 0}}
th,td{{border:1px solid #ccc;padding:6px 8px;text-align:left;font-size:14px}}
th{{background:#f3f4f6}} .tok{{background:#111;color:#0f0;padding:8px 12px;
font-family:monospace;display:inline-block;border-radius:4px}}
.warn{{background:#fef3c7;border-left:4px solid #f59e0b;padding:12px;margin:1rem 0}}</style>
<h1>Rebalance brief — {order_file.stem}</h1>
<div class="warn"><b>Read this before approving.</b> Delete or edit any row you do not
like — editing invalidates the token below and forces a fresh review, which is the
point. Nothing is sent until you run <code>execute</code> with the token and type the
confirmation phrase.</div>
<p><b>Portfolio as of:</b> {book.asof.date()} &middot;
<b>Capital:</b> Rs.{book.capital_inr:,.0f} &middot;
<b>Positions:</b> {book.n_positions} &middot;
<b>Cash floor (regime):</b> {book.cash_floor:.0%} &middot;
<b>Ex-ante vol:</b> {book.ex_ante_vol:.1%}</p>
<p><b>Estimated total cost of this rebalance:</b> Rs.{est_cost:,.0f}</p>
<h2>Buys ({len(buys)})</h2>
<table><tr><th>symbol</th><th>side</th><th>qty</th><th>limit</th><th>value</th>
<th>sleeves</th><th>P(up)</th><th>stop</th><th>reason</th></tr>{rows(buys)}</table>
<h2>Sells ({len(sells)})</h2>
<table><tr><th>symbol</th><th>side</th><th>qty</th><th>limit</th><th>value</th>
<th>sleeves</th><th>P(up)</th><th>stop</th><th>reason</th></tr>{rows(sells)}</table>
<h2>Approval token</h2>
<p class="tok">{token}</p>
<p>Run: <code>python -m src.orchestration.cli execute --file {order_file.name} --token {token}</code></p>
"""
    p = order_file.with_suffix(".html")
    p.write_text(html, encoding="utf-8")
    return p
