# Momentum downside-risk experiment

Run `momentum_risk.py` with the same Python 3.12 launcher as `neural_backtest.py`.
Existing libraries are read from <your venv>. The experiment writes only to
data/reports/momentum_risk_experiment and does not alter the live strategy.

The stock universe, monthly top-ten 63-session momentum selection, integer
shares, next-open fills and cost assumptions match the previous momentum run.
Its daily equity curve was reproduced to within one paisa. All cash balances
reconcile with saved fill ledgers. All training labels end before 2022.

Random forest and histogram gradient boosting regress the worst future
21-session closing loss relative to the next executable open. Their inputs
are the last observation, mean and standard deviation of 20-session sequences
of the five price-return/volatility features. LSTM uses the same full sequences;
three independently trained seeds (17, 29, 43) are averaged. Models train through
2021. Portfolio predicted risk is the average forecast for the ten momentum
stocks; this is a heuristic, not a calibrated portfolio loss quantile.

Exposure equals risk budget divided by predicted risk, clipped to 25%-100%.
Each model's budget is selected from 2%, 4%, 6% using 2022 Calmar only. This
small validation window is noisy. Models remain frozen during 2023-2026.
That later period was already examined in the earlier experiment and is not
a fresh research holdout. The models were not selected on that period's results.

Both full momentum and fixed 50% exposure are comparison controls. Less
exposure alone reduces losses; this does not prove predictive skill. In this
run both tree models reduce drawdowns but have lower CAGR/drawdown ratios than
plain momentum. LSTM fails to reduce the maximum drawdown. The fixed 50%
control has a slightly higher ratio than all tested models.

Limitations inherited from the initial experiment: current-survivor universe,
40-stock training-liquidity selection, common complete-date intersection
(186 dates removed), constant 10bp slippage each side, no circuit constraints,
no dividend cashflows, no stops, no interest on cash, no final liquidation.
Evaluation ends 9 November 2026 to match the original comparison. Figures
are simulated after modelled costs, not broker P&L. Source data and execution
assumptions have not received an independent market-data audit.

Outputs include comparison PNG, per-strategy daily equity and exposure CSVs,
fill CSVs, model weights, the entire validation grid, and results.json.
