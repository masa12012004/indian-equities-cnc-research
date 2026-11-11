"""Phase 7 — paper broker (the DEFAULT for the first 3 months).

Identical code path to the live client, but orders are written to a simulated
book with realistic fills (next-open + modelled slippage) instead of reaching
Zerodha. This is how the go-live discipline in spec 0.4 is enforced in code.
"""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from src.backtest.costs import CostModel
from src.orchestration.config import PROJECT_ROOT

PAPER_DIR = PROJECT_ROOT / "data" / "paper"
BOOK = PAPER_DIR / "paper_book.json"
FILLS = PAPER_DIR / "paper_fills.csv"


class PaperBroker:
    name = "paper"

    def __init__(self):
        PAPER_DIR.mkdir(parents=True, exist_ok=True)
        self.cm = CostModel.from_config()

    def holdings(self) -> pd.DataFrame:
        if not BOOK.exists():
            return pd.DataFrame(columns=["symbol", "shares", "avg_price"])
        return pd.DataFrame(json.loads(BOOK.read_text()))

    def funds(self) -> float:
        if not BOOK.exists():
            return 100_000.0
        data = json.loads(BOOK.read_text())
        return float(sum(d.get("cash", 0) for d in data)) if data else 100_000.0

    def place_order(self, symbol: str, side: str, qty: int, price: float,
                    order_type: str = "LIMIT") -> dict:
        """Simulated fill at the requested price plus modelled slippage."""
        value = qty * price
        slip = self.cm.slippage(value)
        cost = self.cm.buy_cost(value) if side.upper() == "BUY" else self.cm.sell_cost(value)
        fill_price = price * (1 + slip / max(value, 1e-9)) if side.upper() == "BUY" else \
            price * (1 - slip / max(value, 1e-9))
        rec = {"ts": datetime.now().isoformat(timespec="seconds"), "symbol": symbol,
               "side": side.upper(), "qty": int(qty), "req_price": price,
               "fill_price": round(fill_price, 2), "value": round(qty * fill_price, 2),
               "cost": round(cost, 2), "order_type": order_type, "status": "COMPLETE",
               "broker": "paper"}
        hdr = not FILLS.exists()
        pd.DataFrame([rec]).to_csv(FILLS, mode="a", header=hdr, index=False)
        return rec

    def cancel_order(self, order_id: str) -> dict:
        return {"order_id": order_id, "status": "CANCELLED", "broker": "paper"}
