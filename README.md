# Options volatility trading

Forecast NIFTY volatility with GARCH(1,1), compare it with option implied volatility (IV), and backtest monthly at-the-money straddles on the difference. Research only: nothing here places orders.

| Phase | Work | Status |
|---|---|---|
| 1 | Get and clean the data from Upstox | Done |
| 2 | Average of close-to-close, Parkinson and Garman-Klass volatility | Done |
| 3 | GARCH(1,1) forecast, using that average as input | Done |
| 4 | Backtest the straddle strategy, with costs | Next |

## Method
For each day a new trade is possible:
1. Take the last 4 years (252 x 4 sessions) of NIFTY daily prices and group them into 48 months of 21 sessions (open/high/low/close). The reference method used calendar months, which leaves part-months at both ends of the window.
2. Calculate monthly log returns and the three volatility estimates, then average the three.
3. Fit GARCH(1,1) by maximum likelihood (SLSQP). The average volatility is the long-run level and the starting value. Forecast the next 21 sessions. Two versions are kept: daily returns (main) and monthly returns (as in the reference method).
4. If the forecast is above IV, buy the straddle. If it is below IV, sell it.
5. Hold for about 5 sessions, with one position at a time, then exit at the same strike's price.
6. Report total P&L, number of trades, win rate, average win and loss, and profit factor.

## Corrections to the reference method
The process follows a course notebook written for the S&P 500. These errors in it must not be carried over:
- **Exit value counted twice.** Call + put at exit was assigned to both legs and then summed.
- **Parkinson and Garman-Klass not averaged.** The squared terms were summed over all months without dividing by the number of months.
- **Garman-Klass used close-to-close returns.** It should use open-to-close, ln(Close/Open).
- **Units.** The forecast is monthly and IV is annual, so multiply the forecast by sqrt(12) before comparing.

## Forecast accuracy before the backtest period
Scored against the volatility of the following 21 sessions, 10 Jan 2014 to 27 Aug 2024 (2,628 sessions). Lower RMSE and QLIKE are better. The rule, set before seeing the results: the version with the lower error is the main one.

| Forecast | RMSE (points) | Average bias (points) | QLIKE |
|---|---|---|---|
| Phase 2 average alone | 9.27 | +2.92 | 0.603 |
| GARCH, monthly returns | 9.05 | +2.14 | 0.585 |
| **GARCH, daily returns (main)** | **7.49** | **+1.17** | **0.346** |
| Last 21 days' volatility, no model | 8.27 | +0.01 | 0.360 |

## Data
Market data is not included in this repository: it comes from Upstox and may not be ours to redistribute. `straddle_garch/data/clean/DATA_DICTIONARY.md` explains every column, check and known limit. To build the tables with your own Upstox Plus account:

    python straddle_garch/phase1_get_data.py      # needs an Upstox Plus token file, see the script
    python straddle_garch/phase1_clean_data.py    # no network needed
    python straddle_garch/phase2_volatility.py
    python straddle_garch/phase3_garch.py         # about a minute

Never commit a token. Files with "token" in the name are ignored by git.
