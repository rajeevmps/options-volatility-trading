# Options volatility trading

Forecast NIFTY volatility with GARCH(1,1), compare it with option implied volatility (IV), and backtest monthly at-the-money straddles on the difference. Research only: nothing here places orders.

## Summary
**No proven edge. Do not trade these strategies with real money.**
- The latest version (Phase 8: capped-loss option selling chosen by expected value) is positive in development but unproven, and lost money in its most recent 19 trades.
- Eight possible improvements were tested against it (Phase 9). None passed, so the rules are unchanged and frozen as `baseline-v1`.
- The earlier intraday candidate (sell when IV is above the GARCH forecast) failed its final test: -6 points over 60 trades.
- Holding monthly straddles for days: NIFTY options were slightly overpriced (average IV 13.5%, against 12.2% realised during the trades), so selling straddles earned money before costs. Costs used up nearly all of it.
- The GARCH forecast did not pick better trades than always selling.
- Selling only while India VIX is falling did not help either, in the backtest or in 14 years of earlier data.
- Strategies were developed on 1 Oct 2024 to 29 May 2026. The final-test data, 1 June to 15 December 2026, has now been used once, on the intraday candidate. It can no longer serve as untouched data for intraday ideas.

| Phase | Work | Status |
|---|---|---|
| 1 | Get and clean the data from Upstox | Done |
| 2 | Average of close-to-close, Parkinson and Garman-Klass volatility | Done |
| 3 | GARCH(1,1) forecast, using that average as input | Done |
| 4 | Backtest the straddle strategy, with costs | Development period done; final test not run |
| 5 | Same trades, delta-hedged daily with futures | Development period done; final test not run |
| 6 | Sell only while India VIX is falling | Development period done; final test not run |
| 7 | Intraday: sell weekly straddles at 09:20, close at 15:15 | Done; candidate failed the final test |
| 8 | Intraday: z-score strikes, real probabilities, expected value | Development result; needs new data to confirm |
| 9 | Audit and improvement tests | Done; no change kept |
| 10 | Paper trading of the frozen Phase 8 rules | Script ready; no live day recorded yet |
| 11 | Expiry-day volatility; no trades on event days | Done; neither improved the strategy |
| 12 | Stops, hedging, position size, drawdown control | Done; 1% sizing and drawdown control kept |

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

## Backtest, development period
1 Oct 2024 to 25 May 2026, 77 trades, one lot, after brokerage, taxes and 0.5% slippage per order. Results are in index points per unit. The rules were fixed before the first run and are listed in `phase4_backtest.py`. Data from 1 June 2026 is held back for a single final test.

| Strategy | Net points | Win rate | Profit factor | Average per trade (95% range) |
|---|---|---|---|---|
| **GARCH, daily returns (main)** | **+97** | 49% | 1.02 | +1 (-43 to +43) |
| GARCH, monthly returns | +1,070 | 49% | 1.23 | +14 (-29 to +57) |
| Last 21 days' volatility | -1,607 | 51% | 0.74 | -21 (-65 to +20) |
| Always sell | +606 | 64% | 1.12 | +8 (-37 to +48) |
| Always buy | -2,162 | 31% | 0.67 | -28 (-68 to +16) |

**The main strategy does not show an edge.** It roughly breaks even, does worse than always selling, and loses money from four of the five possible starting days. Every range includes zero, so none of these strategies is proven, including the monthly one.

## Delta-hedged backtest, development period
The same 77 trades at 10 lots, hedged at every close with whole NIFTY futures lots. Futures prices are implied from put-call parity. Rules are in `phase5_hedged.py`.

| Strategy | Before costs | Costs | Net points | Average per trade (95% range) |
|---|---|---|---|---|
| **GARCH, daily returns (main)** | +986 | 1,138 | **-151** | -2 (-29 to +26) |
| GARCH, monthly returns | +1,474 | 1,138 | +336 | +4 (-23 to +32) |
| Last 21 days' volatility | +879 | 1,134 | -255 | -3 (-32 to +24) |
| Always sell | +1,234 | 1,135 | +99 | +1 (-28 to +27) |
| Always buy | -1,234 | 1,137 | -2,370 | -31 (-56 to -2) |

IV averaged 13.5% against 12.2% realised during the trades, so selling volatility earned a premium before costs, but costs used up nearly all of it. The main GARCH signal lost money from all five possible starting days and did not beat always selling. If trades start one session after the signal, every strategy loses money.

## VIX filter
Idea from a second course notebook, which sells S&P 500 straddles while VIX is below its 5-day average and exits when it is not. That notebook calculates a stop-loss and a profit target but never applies them, and it ignores costs. Here they are applied, costs are included, and the GARCH condition (IV above forecast) is added. The main version, chosen before the first run, uses all three. Rules are in `phase6_vix_filter.py`.

Development period, 10 lots, net index points per unit after costs:

| Version | Trades | Unhedged | Delta-hedged |
|---|---|---|---|
| VIX filter only | 47 | -1,209 | -514 |
| VIX filter + stops | 53 | -466 | -528 |
| VIX filter + GARCH | 21 | -1,098 | -184 |
| **VIX filter + GARCH + stops (main)** | 22 | **-223** | **-73** |
| Always sell, no filter | 77 | +783 | +99 |

Check on earlier data, 2010 to September 2024: no option prices exist for this period, so the gain from selling is approximated from VIX and NIFTY, in volatility points over 5 sessions. It was 0.53 when VIX was falling and 0.65 when it was not (t = -0.5, no reliable difference). The result does not support doing the opposite either.

## Intraday strategy
1-minute data, nearest weekly expiry, 404 sessions, 10 lots. Decided on the 09:19 close, filled at the 09:20 open, closed at the 15:15 open. Costs include 0.5% slippage per order, doubled on stops. Rules are in `phase7_intraday.py`.

| Version | Trades | Net points | Per trade (95% range) | Sharpe | Worst day |
|---|---|---|---|---|---|
| Sell every day | 404 | +743 | +2 (-5 to +9) | 0.42 | -409 |
| Sell every day, 30% stop per leg | 404 | -561 | -1 (-7 to +4) | -0.41 | -148 |
| Sell only if IV > GARCH forecast | 169 | +2,248 | +13 (+2 to +25) | 1.80 | -271 |
| **IV > GARCH, 30% stop per leg (main)** | 169 | **+277** | +2 (-8 to +12) | 0.25 | -148 |
| Buy every day | 404 | -3,332 | -8 (-15 to -1) | -1.89 | -256 |

**The main version roughly breaks even.** A stop was hit on 86% of its trading days, and the stops cost more than they saved.

**"IV > GARCH, no stop" is a lead, not a proven strategy.** It was a comparison version, picked out after seeing the results.
- For: profitable at every threshold tried (0.9 to 1.2 times the forecast), exit time (12:00 to 15:25) and slippage level (0 to 1%). Only 0.3% of random day selections did as well. Results improve as IV rises above the forecast.
- Against: 81% of the profit came from January to June 2025, and January to May 2026 lost 108 points over 60 trades. About 20 strategy versions have been tested on these dates, so one good-looking result is expected by luck. A simpler filter (IV above the last 21 days' volatility) did about as well. Profit shrinks when entry is later. Without a stop, the loss on a sudden large move has no limit.

### Final test: failed
The rules and the verdict were fixed and published in commit `9464f9f` before the data was downloaded. 1 June to 15 December 2026, 136 sessions, 10 lots, run once.

| Version | Trades | Net points | Per trade (95% range) |
|---|---|---|---|
| **IV > GARCH, no stop (candidate)** | 60 | **-6** | 0 (-17 to +14) |
| Sell every day (context only) | 136 | -352 | -3 (-13 to +7) |
| Sell every day, 30% stop (context only) | 136 | +548 | +4 (-3 to +11) |
| IV > GARCH, 30% stop (context only) | 60 | +273 | +5 (-8 to +16) |
| Buy every day (context only) | 136 | -511 | -4 (-13 to +6) |

The rule was "zero or less: dropped", so the candidate is dropped. Its average fell from 13 points per trade to none. The versions with stops did better this time, after doing worse in development. That reversal is typical of noise, and they were not the version under test.

## Expected-value strategy
**Standard deviation forecast.** Built from 1-minute data and tested alone on 428 sessions, January 2023 to September 2024, against a pass mark set beforehand. QLIKE error: 0.240, against 0.316 for GARCH and 0.456 for the last 21 days' volatility. Passed.

**NIFTY moves are not normally distributed.** Measured in forecast standard deviations, 7.0% of moves were beyond 2 SD (normal curve: 4.5%) and 1.4% beyond 3 SD (normal curve: 0.3%). The strategy therefore uses the past z-scores themselves as probabilities.

**Rule.** At 09:19, price an iron condor (sell at 1 SD, buy at 2 SD) and an iron fly (sell at the money, buy at 2 SD). Calculate each one's average profit over all past z-scores after costs. Trade the better one only if that is above zero, from 09:20 to 15:15. The bought options cap the loss. Full rules are in `phase8_ev_strategy.py` and were committed before the first run.

1 October 2024 to 15 December 2026, 538 sessions, 10 lots, after costs:

| Version | Trades | Net points | Per trade (95% range) | Win rate | Profit factor |
|---|---|---|---|---|---|
| **Best structure, EV above zero (main)** | 64 | **+873** | +14 (-7 to +33) | 66% | 1.55 |
| Same, probabilities from the normal curve | 74 | +701 | +9 (-8 to +27) | 64% | 1.38 |
| Iron condor every day | 538 | -1,315 | -2 (-5 to 0) | 53% | 0.74 |
| Iron fly every day | 538 | -1,944 | -4 (-8 to 0) | 48% | 0.77 |

- For: predictions matched results (expected +12.5 points and 67% wins; actual +13.6 and 66%), and higher EV thresholds gave higher profit per trade.
- Against: the range includes zero, five trades make up nearly all the profit, and June to December 2026 lost 273 points over 19 trades. All of this data had been used by earlier phases, so this is not a fair final test.
- Confirming an edge as large as the backtest average needs about 260 new trades. The strategy trades about 30 times a year.

## Audit and improvement tests
The plan and pass marks were committed before any test was run (`phase9_improve.py`).

**Audit.** No calculation error or look-ahead was found. The weak point is execution: if every leg got the worst price of its minute, both ways, +873 points becomes -449. That is an extreme case, but there is no bid and ask history to measure the real one. Some tax rates rest on secondary sources (see `cost_schedule.csv`).

**Where the profit comes from** (average points per trade): time decay +78.7, NIFTY's moves -62.2, change in implied volatility +0.4, fills -0.2, costs -3.0. So the profit is options priced for bigger moves than happened, not falling implied volatility. Expiry days made +966 points and other days -93.

**June to December 2026.** Time decay earned about the same (76 against 80 points), but NIFTY's moves cost more (82 against 54). The SD forecast was accurate over all days in that period, yet squared moves on the 19 traded days averaged 1.7 times the forecast. A fall this large has about a 4% chance if nothing changed, so it is a warning but not proof that the edge is gone.

**The best five trades.** They made 820 of the 873 points, and the worst five lost 774. A normal sample with this average and spread would show about 817 for the best five. This is what a small average with a large spread looks like, not a few freak trades.

| Change, tested alone | Test | Result |
|---|---|---|
| Probabilities by VIX level | Forecast accuracy | Worse |
| Probabilities by opening gap | Forecast accuracy | Worse |
| Probabilities by expiry day or not | Forecast accuracy | No reliable gain |
| NIFTY and implied volatility simulated together, strike by strike | Error in predicted profit | No gain |
| Minimum edge after doubled slippage and SD error | Daily return on maximum loss | No reliable gain; 31 trades |
| Choose by EV / expected shortfall | Same | No reliable gain |
| Five more structures, including lopsided ones | Same | Significantly worse |
| Expiry days only | Same | No reliable gain |

- Some rejected changes show a higher backtest profit, for example VIX level (+1,039). They were not kept, because they forecast worse.
- Risking 1% of a Rs 25 lakh account per trade, instead of 10 lots, cuts the largest drawdown from 14% to 3% of the account, but doesn't improve profit relative to drawdown. It limits risk; it doesn't add edge.
- Return on margin was not measured: past margin requirements are not available. Maximum loss was used instead.

## Expiry-day volatility and event days
The plan was committed before the test was run (`phase11_expiry_events.py`). Neither idea improved the strategy.

**SD forecast on 181 expiry days**, July 2023 to December 2026 (lower error is better):

| Forecast | QLIKE error | p after correction | Result |
|---|---|---|---|
| Baseline, daily volatility | 0.240 | | |
| Volatility of past expiry days only | 0.243 | 0.57 | No gain |
| Baseline plus an expiry-day term | 0.232 | 0.07 | Close, but did not pass |

Between 09:20 and 15:15, expiry days were about as volatile as other days (variance ratio 0.97), so there is little for an expiry-only forecast to add.

**Event days:** RBI policy, Union Budget, general election, and the session after a US Fed decision. Over 64 such days since late 2022, moves were not reliably larger than forecast (p = 0.11); the 2024 election days were the clear exception. Skipping event days took the backtest from +873 points (64 trades) to +388 (60 trades). The four skipped trades all won, which is far too few to conclude that event days are good to trade.

## Risk management and position size
The plan was committed before the test was run (`phase12_risk.py`). Results are shown as a share of each trade's maximum loss. Exit rules were judged on all 538 sessions, because 64 trades are too few.

| Rule | Worst 5%, all sessions | Average, all sessions | Net points, 64 trades | Decision |
|---|---|---|---|---|
| No stop (baseline) | -76% | -2.9% | +873 | |
| Stop at 50% of maximum loss | -59% | -3.3% | +819 | Not kept |
| Trailing stop | -63% | -3.2% | +603 | Not kept |
| Stop and trailing stop | -58% | -3.3% | +648 | Not kept |
| Intraday futures hedge | -49% | -3.3% | +547 | Not kept |

- All four reliably cut the worst losses. None met the condition of not lowering the average, although the drop is small and could be chance. They work like insurance: less pain for a small price, not extra profit. The hedge uses NIFTY's move as a stand-in for the futures price.
- Halving size after the SD forecast has been too low was not kept: those days did better, not worse.
- **Position size: 1% of capital at risk per trade.** If there is no edge, the 95% drawdown over 260 trades is 18% of capital; at 2% it is 33%.
- **Drawdown control kept:** half size while 5% below the peak, a quarter while 10% below. In simulation, the 95% drawdown falls from 10% to 8% of capital for slightly less profit (from 18% to 11% if there is no edge).
- The simulations use trading costs at 10 lots. Costs per unit are higher at 1 or 2 lots.

## Paper trading
`phase10_paper.py` runs the frozen rules on live prices and records bid and ask, which the backtest lacks. It cannot place orders. Replaying four past days gave the same decisions, expected values and profits as the backtest. The accept and reject rules are fixed in the file. A second version that skips event days is tracked alongside, at the user's request.

## Data
Market data is not included in this repository: it comes from Upstox and may not be ours to redistribute. `straddle_garch/data/clean/DATA_DICTIONARY.md` explains every column, check and known limit. To build the tables with your own Upstox Plus account:

    python straddle_garch/phase1_get_data.py      # needs an Upstox Plus token file, see the script
    python straddle_garch/phase1_clean_data.py    # no network needed
    python straddle_garch/phase2_volatility.py
    python straddle_garch/phase3_garch.py         # about a minute
    python straddle_garch/phase4_backtest.py      # development period only
    python straddle_garch/phase5_hedged.py        # development period only
    python straddle_garch/phase6_vix_filter.py    # development period only
    python straddle_garch/phase7_get_intraday.py  # needs the token file
    python straddle_garch/phase7_intraday.py
    python straddle_garch/phase8_day_sd.py --download && python straddle_garch/phase8_day_sd.py
    python straddle_garch/phase8_ev_strategy.py --download && python straddle_garch/phase8_ev_strategy.py
    python straddle_garch/phase9_improve.py --audit        (also --diagnose, --models, --rules, --robust)
    python straddle_garch/phase11_expiry_events.py
    python straddle_garch/phase12_risk.py
    python straddle_garch/phase10_paper.py open            (start 09:00 to 09:20; close before 15:15; report any time)

Never commit a token. Files with "token" in the name are ignored by git.
