"""CLI for the Indian Equity Swing System.

    python -m src.orchestration.cli doctor      # environment health check
    python -m src.orchestration.cli ingest      # Phase 1 — data layer
    python -m src.orchestration.cli features    # Phase 2 — feature store
    python -m src.orchestration.cli news        # Phase 3 — news & NLP
    python -m src.orchestration.cli train       # Phase 4 — model layer
    python -m src.orchestration.cli rebalance   # Phase 5/7 — target book + DRY-RUN orders
    python -m src.orchestration.cli backtest    # Phase 6 — validation (GO/NO-GO)
    python -m src.orchestration.cli execute ... # Phase 7 — interactive only, never scheduled
    python -m src.orchestration.cli monitor     # Phase 8 — dashboard + monitoring
    python -m src.orchestration.cli report      # dashboard / daily brief
    python -m src.orchestration.cli killswitch engage|release|status

Built on stdlib argparse so it runs before the full stack is installed.
"""

from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="swing", description="Indian Equity Swing System — CLI.")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Verify environment, config, credentials, hardware budget.")
    sub.add_parser("ingest", help="[Phase 1] IIFL OHLCV + corp actions + universe ingestion.")
    sub.add_parser("features", help="[Phase 2] Build the point-in-time feature store.")

    p_news = sub.add_parser("news", help="[Phase 3] News & NLP pipeline.")
    p_news.add_argument("--full", action="store_true", help="all universe symbols (~2h)")
    p_news.add_argument("--sample", type=int, default=40, help="validation sample size")
    p_news.add_argument("--rpm", type=int, default=20, help="requests/min (politeness cap)")

    sub.add_parser("train", help="[Phase 4] Train + validate the model (CPCV).")

    p_reb = sub.add_parser("rebalance", help="[Phase 5/7] Target book + DRY-RUN order file.")
    p_reb.add_argument("--capital", type=float, default=None, help="override capital")
    p_reb.add_argument("--phase5", action="store_true",
                       help="run the Phase 5 gate report (optimiser vs HRP vs equal-weight)")

    p_bt = sub.add_parser("backtest", help="[Phase 6] Walk-forward backtest — PROJECT GO/NO-GO.")
    p_bt.add_argument("--null-runs", type=int, default=200, help="random-null simulations")

    p_ex = sub.add_parser("execute", help="[Phase 7] Transmit an APPROVED order file (interactive).")
    p_ex.add_argument("--file", required=True, help="order CSV from `rebalance`")
    p_ex.add_argument("--token", required=True, help="approval token printed in the brief")
    p_ex.add_argument("--live", action="store_true",
                      help="use the real broker (also needs LIVE_TRADING_ENABLED=true)")

    sub.add_parser("monitor", help="[Phase 8] Monitoring, drift, dashboard.")
    p_rep = sub.add_parser("report", help="Regenerate the dashboard / daily brief.")
    p_rep.add_argument("--brief", action="store_true", help="daily brief only")

    p_ks = sub.add_parser("killswitch", help="Block or unblock all order paths.")
    p_ks.add_argument("action", choices=["engage", "release", "status"])

    sub.add_parser("phase7", help="[Phase 7] Run the execution gate self-test.")
    sub.add_parser("audit", help="Cross-phase correctness audit — find real defects.")
    p_pa = sub.add_parser("paper",
        help="Live fake-money simulator — Rs.1L, hourly ticks, real costs.")
    p_pa.add_argument("--capital", type=float, default=100_000.0, help="starting capital")
    p_pa.add_argument("--replay", type=int, metavar="DAYS", default=0,
                      help="replay the last N days of hourly candles instead of waiting")
    p_pa.add_argument("--honest-from", metavar="DATE", default="",
                      help="refit the model on rows <= DATE before replaying, so the "
                           "replay window is genuinely out of sample (the production "
                           "model is fitted on the whole panel). e.g. 2025-04-01")
    p_pa.add_argument("--status", action="store_true", help="print the account and exit")
    p_pa.add_argument("--reset", action="store_true", help="wipe and restart at the capital")
    p_pa.add_argument("--of", choices=["live", "replay"], default="live",
                      help="which ledger --status / --reset / --chart act on (default: live)")
    p_pa.add_argument("--chart", action="store_true",
                      help="write an equity-curve PNG for the ledger and exit")
    p_pa.add_argument("--chart-run", metavar="TAG", default="",
                      help="chart an ARCHIVED replay from data/paper/replay/runs/ "
                           "(pass the tag, e.g. replay_20260904-153012_596d; "
                           "'list' prints the available tags)")

    p_sp = sub.add_parser("splits",
        help="Train/test/validation split backtest — three eras, three equity curves.")
    p_sp.add_argument("--capital", type=float, default=100_000.0,
                      help="starting capital for EACH segment")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    c = args.command

    if c == "doctor":
        from src.orchestration.doctor import run_doctor
        return run_doctor()

    if c == "ingest":
        from src.ingest.phase1 import run
        return 0 if run() else 1

    if c == "features":
        from src.features.phase2 import run
        return 0 if run() else 1

    if c == "news":
        from src.news.phase3 import run
        return 0 if run(sample=args.sample, full=args.full, per_min=args.rpm) else 1

    if c == "train":
        from src.models.phase4 import run
        return 0 if run() else 1

    if c == "rebalance":
        if args.phase5:
            from src.portfolio.phase5 import run
            return 0 if run() else 1
        from src.execution.phase7 import rebalance
        rebalance(capital=args.capital)
        return 0

    if c == "backtest":
        from src.backtest.phase6 import run
        return 0 if run(null_runs=args.null_runs) else 1

    if c == "execute":
        from src.execution.phase7 import execute
        return execute(args.file, args.token, live=args.live)

    if c == "paper":
        from src.paper import simulator, state as pstate
        if args.reset and not args.replay:
            pstate.set_namespace(args.of)
            pstate.reset(args.capital, ns=args.of)
            print(f"Paper account [{args.of}] reset to Rs.{args.capital:,.0f} "
                  f"({pstate.paper_dir(args.of)})")
            return 0
        if args.chart or args.chart_run:
            from src.paper.chart import list_runs, plot_equity
            if args.chart_run == "list":
                tags = list_runs()
                print("\n".join(tags) if tags else
                      "no archived replays yet — run `paper --replay N` first")
                return 0
            pstate.set_namespace(args.of)
            png = plot_equity(args.of, run_tag=args.chart_run or None)
            return 0 if png else 1
        if args.status:
            simulator.status(args.capital, mode=args.of)
            return 0
        if args.replay:
            simulator.run_replay(days=args.replay, capital=args.capital,
                                 honest_from=args.honest_from or None)
            return 0
        simulator.run_live(capital=args.capital)
        return 0

    if c == "splits":
        from src.backtest.splits import run
        return 0 if run(capital=args.capital) else 1

    if c == "audit":
        from src.audit import run
        return 0 if run() else 1

    if c == "phase7":
        from src.execution.phase7 import run
        return 0 if run() else 1

    if c == "monitor":
        from src.orchestration.phase8 import run
        return 0 if run() else 1

    if c == "report":
        from src.orchestration import report as rep
        if args.brief:
            print(f"Daily brief: {rep.daily_brief()}")
        else:
            from src.orchestration.phase8 import run
            return 0 if run() else 1
        return 0

    if c == "killswitch":
        from src.execution import killswitch as ks
        if args.action == "engage":
            ks.engage("cli"); print(f"KILL SWITCH ENGAGED — {ks.KILL_FILE}")
        elif args.action == "release":
            ks.release(); print("Kill switch released.")
        else:
            print(f"Kill switch: {'ACTIVE' if ks.is_active() else 'clear'}")
        return 0

    print(f"Unknown command: {c}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
