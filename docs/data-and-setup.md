# Data and setup

## Local inputs

The project uses `data/` for local inputs and outputs; this entire directory is excluded from publication. No universe exports, prices, feature stores, models or account ledgers are bundled.

The universe loader expects files matching `data/universe/S*_screener_*.csv`. Provide normalized columns `nse_symbol`, `company_name` and `screen_id`; optional fields include `market_cap_cr`, `sector` and `industry`. Supply memberships consistent with `config/screens.yaml` and document their effective dates to avoid survivorship bias.

The symbol master reads a locally acquired `iifl_contracts_NSEEQ.json` file. Root data utilities support IIFL acquisition and bulk OHLCV preparation. Review their help, API access and required inputs before use. `tickertape.py` provides a manual CSV import path; authenticated request exports must remain private. Scraping helpers are not permission to automate a provider: respect provider terms, access controls and rate limits.

`config/settings.yaml` defines local paths and compute budgets. Other YAML files contain screen, cost and universe assumptions. Review these for your research question before running the pipeline.

## Credentials

Copy `.env.example` to `.env` only in your local checkout. Populate IIFL credentials only for authorized market-data access. Leave Kite credentials blank and live trading disabled while conducting offline research. Existing environment variables can override local settings, so check the effective configuration before running anything broker-connected.

Cached IIFL sessions, order approvals, browser cookies, cURL/HAR captures and Telegram credentials must never be committed. Runtime broker logs can also contain sensitive information; keep the entire data directory private.

## Local state

DuckDB stores, features, reports, paper-account JSON files and order CSVs are runtime artifacts. A clean clone does not include them; downstream commands will need upstream inputs and generated artifacts. Paper replay is simulated execution, not a substitute for out-of-sample research or live-fill validation.

The scheduler generator uses the current Python interpreter in this publication copy. Generated launchers and registration files are excluded, and no tasks have been registered. Review task definitions before using that optional component.
