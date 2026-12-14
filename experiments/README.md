# LSTM and reinforcement learning research experiment

Run `neural_backtest.py` with the bundled Python 3.12 runtime. Dependencies are
loaded from the existing `<your venv>/Lib/site-packages` directory. Outputs go to
`data/reports/neural_experiment`: separate PNGs, daily equity CSVs, fill ledgers,
model parameters, and a JSON manifest with results and limitations.

The fixed seed is 17. The 40-stock universe is selected by median traded value
in 2017–2021, requiring at least 1,000 training observations. The source universe
still has survivorship bias. Prices are the project's supplied daily data;
corporate-action correctness is inherited from those inputs. Only dates with
complete positive prices for all selected stocks are used.

The pooled LSTM uses 20-session sequences of five normalized return/volatility
features, a 16-unit hidden state and 12 training epochs. It predicts a future
21-session open-to-open return. All training labels end before 2022. It holds
the ten highest predicted returns with equal capital allocations.

The independent reinforcement learning experiment is a Deep Q Network with
three actions: cash, 50% exposure, or full exposure to the ten strongest
63-session momentum stocks. State contains aggregate market features and prior
exposure. Training reward is basket return minus an approximate turnover toll
and a quadratic downside/variance penalty. It uses replay memory, a target
network, epsilon exploration, 180 episodes, and discount 0.95. It does not use
the LSTM. This is an exposure policy comparison, not a comparison between two
identical stock-ranking tasks.

Both train through 2021. Calendar 2022 is reported as validation but is not used
to select settings. The final test starts in January 2023. Monthly signals at
the prior month-end close execute at the next available open. Shares are whole
integers, exposure budgets reserve 1% for costs, sales execute before buys,
and all portfolio cash must reconcile to the fill ledger. Equity is marked
daily, including open positions at the final date without liquidation fees.

Charges use the project's configured delivery-rate assumptions: STT 0.1% per
side, buy stamp duty 0.015%, transaction and SEBI fees plus GST, INR 15.34 per
sell/scrip, and a fixed 10 basis points of slippage per side. This simplified
research simulator does not model stops, circuit locks, dividends, changing
impact with liquidity, or the live system's full portfolio constraints. The
same simulator and cost rules are used for both models and the momentum
baseline. Results therefore should not be compared directly with old Phase 6
equity curves as though every other assumption were identical.

These runs neither replace the production model nor touch live paper ledgers.
