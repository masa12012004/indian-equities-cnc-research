# Publication and safety notes

## What was selected

The publication uses an explicit list of source modules, existing tests, root utility scripts and YAML configurations, plus rewritten documentation and a blank secret template. It does not copy local Git history.

Excluded material includes `.env`, `iifl_session.json`, contract caches, all of `data/`, `.experiment_deps/`, virtual environments, generated scheduler files, experimental scratch outputs, documents, PDFs, logs and account/order state. The published `.gitignore` is stricter than the original, but ignore rules do not erase already tracked content or history.

## Checks

All selected Python source was parsed. Selected text was checked for private-key markers, provider tokens, JWT-like strings, credential literals, personal machine paths and exact matches against locally available credential values. Only filenames and line numbers are reported for possible findings; no secret values are copied into reports.

These checks reduce accidental disclosure risk but do not certify the application secure. The publication is not a dependency vulnerability audit, penetration test, broker integration test or validation of investment results.

## Trading defaults

Live trading is disabled in `.env.example`; approval-token enforcement remains enabled. Source execution controls are retained. Do not treat documentation or a passing unit test as a guarantee that every direct code path prevents orders. Real broker adapters are capable of transmitting transactions when configured.

The source scheduler path was changed to `sys.executable` for portability. The original local project remains unchanged.

## Test result

Passed dependency-free checks for a valid order token, rejection after file modification, rejection of an empty token, and rejection of a non-interactive execution context. The CLI help command also completed successfully. No broker was contacted.

The selected existing pytest tests could not run: the original virtual environment references a missing Python installation, and the available Python has no pytest. The existing suite is included but is not represented as passing. Clean installation, full tests and execution integration remain unverified.
