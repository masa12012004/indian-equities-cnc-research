"""Phase 7 — post-execution reconciliation.

Compares intended vs filled vs broker holdings and writes a slippage report.
Real measured slippage beats an assumption — this feeds back into the Phase 6
cost model.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.orchestration.config import PROJECT_ROOT

REPORTS = PROJECT_ROOT / "data" / "reports"


def reconcile(intended: pd.DataFrame, fills: list[dict],
              broker_holdings: pd.DataFrame | None = None) -> pd.DataFrame:
    f = pd.DataFrame(fills) if fills else pd.DataFrame(
        columns=["symbol", "side", "qty", "fill_price", "req_price"])
    m = intended.merge(f, on=["symbol", "side"], how="outer", suffixes=("_int", "_fill"))
    if "limit_price" in m and "fill_price" in m:
        m["slippage_bps"] = (m["fill_price"] / m["limit_price"] - 1.0) * 10_000
    m["qty_diff"] = m.get("qty_fill", 0) - m.get("qty_int", m.get("qty", 0))
    if broker_holdings is not None and len(broker_holdings):
        m = m.merge(broker_holdings.rename(columns={"shares": "broker_shares"}),
                    on="symbol", how="left")
    return m


def write_report(rec: pd.DataFrame, asof: date | None = None) -> "Path":
    REPORTS.mkdir(parents=True, exist_ok=True)
    p = REPORTS / f"reconciliation_{(asof or date.today()).isoformat()}.csv"
    rec.to_csv(p, index=False)
    return p


def slippage_summary(rec: pd.DataFrame) -> dict:
    if "slippage_bps" not in rec or rec["slippage_bps"].isna().all():
        return {}
    s = rec["slippage_bps"].dropna()
    return {"mean_bps": float(s.mean()), "median_bps": float(s.median()),
            "worst_bps": float(s.abs().max()), "n": int(len(s))}
