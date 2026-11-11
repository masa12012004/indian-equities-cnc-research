# Indian Equities CNC Research

A Python research and paper-trading workspace for Indian cash equities. It combines universe ingestion, market-data storage, features, news analysis, predictive models, portfolio construction, cost-aware backtests and monitoring.

**Research status:** publication does not establish profitability or live-trading readiness. Existing local results have not been rerun for this release. The source includes real broker-order capabilities; keep live trading disabled while evaluating it.

## Architecture

```mermaid
flowchart TD
    U[Authorized universe files] --> I[Market data ingestion]
    I --> D[Local DuckDB and Parquet store]
    D --> F[Features and labels]
    N[News and filings] --> M[Models and validation]
    F --> M
    M --> B[Historical backtests]
    B --> P[Portfolio proposals]
    P --> R[Dry-run order files and reports]
    R --> A[Interactive approval controls]
    A --> E[Paper broker or explicitly enabled Kite integration]
    D --> O[Monitoring and paper simulation]
```

This is a component overview, not a guarantee that every application path enforces every control. Broker integration and research correctness require separate validation.

## Included components

| Path | Purpose |
|---|---|
| `src/ingest/` | Universe loading, contract mapping, storage and data-quality checks |
| `src/features/` | Features, labels and regimes |
| `src/news/` | News ingestion, sentiment and event studies |
| `src/models/` | Model fitting and validation |
| `src/portfolio/` | Expected returns, optimisation, sizing and risk |
| `src/backtest/` | Historical simulation, costs and diagnostics |
| `src/execution/` | Approval tokens, kill switch, paper broker and Kite adapter |
| `src/paper/` | Persistent simulated account and replay tools |
| `src/orchestration/` | CLI, configuration, reports and monitoring |
| `tests/` | Existing unit and regression tests |
| Root utility scripts | Data fetching and universe import helpers |

## Setup

Use Python 3.10 or newer for the source syntax. Dependency compatibility with a specific Python release has not been established; the manifest retains the broad project stack with minimum versions rather than a tested lockfile.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m src.orchestration.cli --help
```

On macOS/Linux use `.venv/bin/python`. Optional model packages may require additional platform support. See [the data guide](docs/data-and-setup.md) before running any data-dependent command.

## Research workflow

After configuring authorized data inputs, the intended CLI sequence is:

`ingest` → `features` → `train` → `backtest` → `rebalance`

The `news` command provides a separate enrichment workflow. `rebalance` stages order files; it should not be interpreted as approval to transmit them. `paper`, `monitor`, `report` and `audit` provide simulation and diagnostics. Run each subcommand with `--help` to inspect its options.

These operations can contact external services, generate or overwrite local outputs, and consume substantial compute. No broker login, live orders, scheduled tasks or full research runs were performed for publication.

## Execution controls

The example configuration sets `LIVE_TRADING_ENABLED=false` and `REQUIRE_APPROVAL_TOKEN=true`. The existing CLI execution path includes a content-linked approval token, an interactive confirmation and a kill switch. These checks are not a security boundary against code modification or direct adapter calls. The broker adapter can place real orders when explicitly configured; it is included as research code, not a certified execution service.

Read [the publication and safety notes](docs/publication-safety.md). There are no ready-to-execute order files or broker sessions in this repository.

## Validation and limitations

- All selected Python files were syntax-checked and the publication contents were screened for credential patterns and known local secret values.
- The existing tests are included. See the publication notes for the subset actually run during preparation.
- Full model training, backtests, API integration and a clean dependency installation have not been validated for this release.
- Universe survivorship, timestamp alignment, repeated parameter search and execution costs can materially affect results.
- Configured fees, margins and provider-specific assumptions are research inputs, not verified current terms.
- No performance claim is made here. Reproduce results using authorized data and independently review implementation before relying on them.

## License

No open-source license has been selected. Public visibility alone does not grant general reuse or redistribution rights.
