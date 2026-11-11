"""Phase 7 — Zerodha Kite Connect (Personal) client: ORDER PLACEMENT ONLY.

Kite Personal is free and provides order placement, GTT, holdings, positions,
funds and margins — but no market data (IIFL covers that).

Safety, enforced here and not merely documented:
  * refuses to construct if the kill switch is engaged
  * refuses to place unless LIVE_TRADING_ENABLED is true
  * enforces per-order value cap and daily order count cap
  * every request/response is logged
This class is never reachable from a scheduled job — only `execute` (interactive,
token-confirmed) constructs it.
"""

from __future__ import annotations

import json
from datetime import date, datetime

from src.execution import killswitch
from src.orchestration.config import PROJECT_ROOT, get_config

ORDER_LOG = PROJECT_ROOT / "data" / "reports" / "logs" / "orders.jsonl"


class KiteBroker:
    name = "kite"

    def __init__(self):
        killswitch.assert_clear()
        cfg = get_config()
        s = cfg.secrets
        if not s.live_trading_enabled:
            raise RuntimeError(
                "LIVE_TRADING_ENABLED=false — refusing to construct a live broker. "
                "Set it in .env only when you genuinely intend to trade real money.")
        s.check_safety_invariant()
        if not s.kite_ready:
            raise RuntimeError("KITE_API_KEY / KITE_API_SECRET missing from .env.")
        try:
            from kiteconnect import KiteConnect
        except ImportError as e:
            raise RuntimeError("kiteconnect not installed (`pip install kiteconnect`).") from e

        self.max_order_value = s.max_order_value_inr
        self.max_daily_orders = s.max_daily_orders
        self.kite = KiteConnect(api_key=s.get("KITE_API_KEY"))
        token = s.get("KITE_ACCESS_TOKEN")
        if not token:
            raise RuntimeError(
                "KITE_ACCESS_TOKEN missing. Generate it once per day:\n"
                f"  1. open {self.kite.login_url()}\n"
                "  2. log in, copy request_token from the redirect URL\n"
                "  3. exchange it via generate_session() and put it in .env")
        self.kite.set_access_token(token)

    # ---------- read-only ----------
    def holdings(self):
        return self.kite.holdings()

    def positions(self):
        return self.kite.positions()

    def funds(self) -> float:
        m = self.kite.margins(segment="equity")
        return float(m.get("available", {}).get("live_balance", 0.0))

    # ---------- order paths ----------
    def _preflight(self, symbol: str, qty: int, price: float):
        killswitch.assert_clear()
        value = qty * price
        if value > self.max_order_value:
            raise RuntimeError(f"Order value Rs.{value:,.0f} exceeds cap "
                               f"Rs.{self.max_order_value:,.0f} ({symbol}).")
        if self._orders_today() >= self.max_daily_orders:
            raise RuntimeError(f"Daily order cap ({self.max_daily_orders}) reached.")

    def _orders_today(self) -> int:
        if not ORDER_LOG.exists():
            return 0
        today = date.today().isoformat()
        return sum(1 for line in ORDER_LOG.read_text(encoding="utf-8").splitlines()
                   if today in line and '"placed"' in line)

    def _log(self, kind: str, payload: dict):
        ORDER_LOG.parent.mkdir(parents=True, exist_ok=True)
        with ORDER_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now().isoformat(timespec="seconds"),
                                "kind": kind, **payload}) + "\n")

    def place_order(self, symbol: str, side: str, qty: int, price: float,
                    order_type: str = "LIMIT") -> dict:
        self._preflight(symbol, qty, price)
        params = dict(variety=self.kite.VARIETY_REGULAR, exchange=self.kite.EXCHANGE_NSE,
                      tradingsymbol=symbol, transaction_type=side.upper(),
                      quantity=int(qty), product=self.kite.PRODUCT_CNC,
                      order_type=order_type, price=round(price, 1) if order_type == "LIMIT" else None)
        self._log("placed", {"symbol": symbol, "side": side, "qty": qty, "price": price})
        oid = self.kite.place_order(**{k: v for k, v in params.items() if v is not None})
        self._log("ack", {"symbol": symbol, "order_id": oid})
        return {"order_id": oid, "symbol": symbol, "status": "PLACED"}

    def cancel_order(self, order_id: str) -> dict:
        self._log("cancel", {"order_id": order_id})
        self.kite.cancel_order(variety=self.kite.VARIETY_REGULAR, order_id=order_id)
        return {"order_id": order_id, "status": "CANCELLED"}

    def place_gtt_stop(self, symbol: str, qty: int, trigger_price: float,
                       last_price: float) -> dict:
        """GTT sell-stop — the risk control from Phase 5 made real."""
        killswitch.assert_clear()
        self._log("gtt", {"symbol": symbol, "qty": qty, "trigger": trigger_price})
        return self.kite.place_gtt(
            trigger_type=self.kite.GTT_TYPE_SINGLE, tradingsymbol=symbol,
            exchange=self.kite.EXCHANGE_NSE, trigger_values=[trigger_price],
            last_price=last_price,
            orders=[{"transaction_type": "SELL", "quantity": int(qty),
                     "order_type": "LIMIT", "product": "CNC",
                     "price": round(trigger_price * 0.995, 1)}])
