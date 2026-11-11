"""Phase 6 — exact Indian equity delivery cost model.

Every backtest number must be net of these or it is a lie (spec 0.1). Itemised
per leg from config/costs.yaml: STT, exchange transaction charge, SEBI turnover
fee, stamp duty (buy only), GST on (brokerage + txn + SEBI), DP charge (per
scrip per SELL day), and slippage.

Zerodha equity delivery brokerage is Rs.0, but the rest is not — on Rs.8-10k
positions this is ~0.25-0.35% round trip, ~2%/yr at 50% monthly turnover.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.orchestration.config import get_config


@dataclass
class CostModel:
    brokerage_pct: float = 0.0
    stt_buy: float = 0.001
    stt_sell: float = 0.001
    stamp_duty_buy: float = 0.00015
    exchange_txn: float = 0.0000297
    sebi_fee: float = 0.000001
    gst: float = 0.18
    dp_per_sell: float = 15.34
    slippage_min_bps: float = 10.0

    @classmethod
    def from_config(cls) -> "CostModel":
        c = get_config().costs
        return cls(
            brokerage_pct=c["brokerage"]["delivery_pct"],
            stt_buy=c["statutory"]["stt_buy_pct"],
            stt_sell=c["statutory"]["stt_sell_pct"],
            stamp_duty_buy=c["statutory"]["stamp_duty_buy_pct"],
            exchange_txn=c["statutory"]["exchange_txn_charge_pct"],
            sebi_fee=c["statutory"]["sebi_turnover_fee_pct"],
            gst=c["statutory"]["gst_pct"],
            dp_per_sell=c["depository"]["dp_charge_per_scrip_per_sell_inr"],
            slippage_min_bps=c["slippage"]["min_bps"],
        )

    def buy_cost(self, value: float) -> float:
        brokerage = value * self.brokerage_pct
        txn = value * self.exchange_txn
        sebi = value * self.sebi_fee
        return (brokerage + txn + sebi) * (1 + self.gst) \
            + value * self.stt_buy + value * self.stamp_duty_buy

    def sell_cost(self, value: float, n_scrips: int = 1) -> float:
        brokerage = value * self.brokerage_pct
        txn = value * self.exchange_txn
        sebi = value * self.sebi_fee
        return (brokerage + txn + sebi) * (1 + self.gst) \
            + value * self.stt_sell + self.dp_per_sell * n_scrips

    def round_trip_cost(self, value: float) -> float:
        return self.buy_cost(value) + self.sell_cost(value)

    def slippage(self, value: float, amihud: float | None = None,
                 vol: float | None = None) -> float:
        """f(illiquidity, order value, volatility), floored at min_bps."""
        bps = self.slippage_min_bps
        if amihud is not None and np.isfinite(amihud):
            bps += min(float(amihud) * 5.0, 40.0)
        if vol is not None and np.isfinite(vol):
            bps += min(max(float(vol) - 0.25, 0.0) * 40.0, 20.0)
        return value * bps / 10_000.0
