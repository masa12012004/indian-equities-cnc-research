"""Phase 7 — execution, broker integration & the approval gate.

No module in this package may be reachable from a scheduled job. Order
transmission requires an explicit, interactive, token-confirmed step.
"""
