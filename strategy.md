# Intraday expected-value strategy for NIFTY options

**Status: promising but not proven. Paper trade only. Do not use real money yet.**

## The idea in one paragraph

Each morning we estimate how far NIFTY is likely to move by 15:15. We then check whether option prices assume a bigger move than that. If they do, we sell the expensive options near the current price and buy cheaper ones further away as protection. We only trade when the average expected profit, after all costs, is above zero. On most days it isn't, so we do nothing.

## The rules

| Step | Time | What happens |
|---|---|---|
| 1 | Before 09:20 | Forecast the standard deviation (SD) of NIFTY's move from 09:20 to 15:15 |
| 2 | 09:19 close | Convert the SD into strikes, using the nearest weekly expiry |
| 3 | 09:19 close | Calculate the expected value (EV) of two structures: iron fly and iron condor |
| 4 | 09:20 | If the better one has an EV above zero, open it. Otherwise, no trade today |
| 5 | 15:15 | Close everything. Nothing is held overnight |

There is no stop-loss. The options we buy limit the loss instead. At most one trade is opened per day.

### The two structures

| | Sell | Buy (protection) |
|---|---|---|
| **Iron fly** | Call and put at the money | Put at -2 SD, call at +2 SD |
| **Iron condor** | Put at -1 SD, call at +1 SD | Put at -2 SD, call at +2 SD |

Both earn money if NIFTY stays near its morning price and lose if it moves far. The fly collects more premium but needs a smaller move to win.

## The statistics behind it

### 1. Standard deviation: how far could NIFTY move today?

The forecast uses 1-minute NIFTY data and combines:
- how much NIFTY moved yesterday, over the last 5 days and over the last 22 days
- the size of the overnight gap
- yesterday's India VIX

It is refitted every day using only earlier days. On 428 separate test days it was clearly more accurate than GARCH.

### 2. Z-score: distance measured in SDs

    z = (strike - NIFTY now) / SD in points

Example: NIFTY is at 25,821 and the SD is 121 points. The strike at z = +2 is 25,821 + 2 x 121 = 26,063, rounded to 26,050.

### 3. Probability: real history, not the bell curve

NIFTY does not follow the normal distribution exactly. Large moves are more common than it predicts:

| Move | Normal curve | NIFTY, measured |
|---|---|---|
| Beyond 1 SD | 31.7% | 30.6% |
| Beyond 2 SD | 4.5% | 7.0% |
| Beyond 3 SD | 0.3% | 1.4% |

Using the normal curve would make option selling look safer than it is. So we use the z-scores of all earlier days since late 2022 as the probabilities.

### 4. Expected value: is this trade worth taking?

For every past z-score, we ask: "If NIFTY moved like that today, what would this trade make?" Then:

    EV = average of all those profits and losses - all costs

Costs include brokerage, taxes, fees and slippage on all 8 orders (4 to open, 4 to close).

- EV above zero: trade.
- EV zero or below: no trade.

### 5. Win rate against risk and reward

A high win rate alone means nothing if the losses are larger than the wins.

    break-even win rate = average loss / (average win + average loss)
                        = 72.3 / (58.7 + 72.3) = 55%

The strategy won 66% of its trades and needed 55% to break even.

### 6. Law of large numbers: how many trades until we know?

A small number of trades can look good or bad by luck. If the true edge equals the backtest average, about **260 new trades** are needed for roughly a 75 to 80% chance of confirming it. If the true edge is 5 points a trade, about 1,900 are needed. The 64 backtest trades don't count, because the rules were developed on that data. (An earlier version of this page said 140, which was too low.)

## Risk management

| Rule | Detail |
|---|---|
| Loss limit per trade | The bought options cap it. No stop-loss |
| Loss limit per day | The same, because there is at most one trade a day |
| Position size | Risk 1% of capital on each trade's maximum loss |
| Drawdown control | Half size while capital is 5% below its peak, a quarter while 10% below |

    lots = capital x 1% / (maximum loss in points x lot size), rounded down

One lot needs about Rs 10 lakh of capital for a typical trade, and about Rs 14 lakh to cover 90% of trades. If the result is 0 lots, skip the trade.

The 1% was chosen so that capital would probably survive even if the strategy has no edge: over 260 trades, the drawdown stayed under 20% in about 98% of simulations.

Stop-loss, trailing stop and futures hedging were tested. They made the worst losses smaller but lowered the average result, so they are not part of the rules.

## Event days

Event days are RBI policy announcements, the Union Budget, general election results and the first session after a US Fed decision. Their dates are known in advance (`event_days.csv`).

The paper trader follows two versions side by side: the original rules, and the same rules without event days. In the backtest, skipping event days removed four trades, all winners worth 485 points. Four trades are too few to say event days are good to trade. Skipping them is a safety choice, not a proven improvement.

## Two real examples from the backtest

### A winning trade: 9 December 2025 (expiry day)

NIFTY was at 25,821, the forecast SD was 121 points and the win probability was 58%.

| Leg | 09:20 price | 15:15 price |
|---|---|---|
| Sell 25800 call | 72.90 | 38.15 |
| Sell 25800 put | 40.15 | 0.15 |
| Buy 26050 call | 7.10 | 0.10 |
| Buy 25600 put | 4.10 | 0.05 |
| **Net premium** | **101.85 received** | **38.15 paid** |

NIFTY ended at 25,836, a move of only 0.14 SD. Profit: 63.70 points, or **62.1 after costs**.

### A losing trade: 11 September 2026 (one session before expiry day)

NIFTY was at 23,259, the forecast SD was 116 points and the win probability was 69%.

| Leg | 09:20 price | 15:15 price |
|---|---|---|
| Sell 23250 call | 111.85 | 241.70 |
| Sell 23250 put | 97.35 | 42.80 |
| Buy 23500 call | 27.65 | 76.35 |
| Buy 23050 put | 35.80 | 17.70 |
| **Net premium** | **145.75 received** | **190.45 paid** |

NIFTY rose to 23,435, a move of 1.52 SD. Loss: 44.70 points, or **49.1 after costs**. A good probability doesn't prevent losing trades. It only means wins should outweigh losses over many trades.

## Backtest results

1 October 2024 to 15 December 2026, 538 sessions, after costs, at 10 lots:

| | Result |
|---|---|
| Trades | 64 (about 30 a year): 53 iron flies, 11 iron condors |
| Net profit | +873 points |
| Average per trade | +13.6 points (95% range: -7 to +33) |
| Win rate | 66% (predicted: 67%) |
| Average win / average loss | +58.7 / -72.3 points |
| Profit factor | 1.55 |
| Largest drawdown | 554 points |
| Worst trade | -181 points |

With **1 lot**, brokerage weighs more:

| | 1 lot |
|---|---|
| Net profit | about Rs 46,000 |
| Largest drawdown | about Rs 39,000 |
| Average maximum risk per trade | about Rs 9,700 |
| Worst trade | about Rs 12,000 |

For comparison, trading every day without the EV rule lost money: -1,315 points for the condor and -1,944 for the fly.

## Why it is not proven

1. **The range includes zero.** The true average could be -7 points per trade.
2. **Recent trades lost money.** June to December 2026: 19 trades, -273 points.
3. **A few trades carry the result.** Without the best five, the profit is only 54 points.
4. **The data was not fresh.** The rules were fixed before the first run, but earlier strategies had already been tested on the same dates.
5. **Fills are estimated.** The data has prices but no bid and ask, so real slippage could be higher than assumed.

## What can go wrong

- **A sudden large move:** the trade can lose close to its maximum. Several losses in a row are normal.
- **A wrong SD forecast:** every other step depends on it.
- **Partial fills:** if only some of the four legs fill, the loss may not be capped. The protective legs should be bought first.
- **Changing markets:** lot sizes, taxes, expiry days and trading hours have all changed during the test period.

## What would prove it

Paper trade these exact rules, with no changes, and record every trade:
- **Reject** after 60, 100, 150 or 200 trades if an average of 5 points is out of reach, or at any time if the drawdown passes 1,250 points.
- **Accept** only at 260 new trades, about 9 years at the current rate. The exact accept and reject rules are in `phase10_paper.py`.

Changing a rule along the way creates a new strategy and restarts the count.

## Where the code is

| File | Purpose |
|---|---|
| `straddle_garch/phase8_day_sd.py` | SD forecast |
| `straddle_garch/phase8_ev_strategy.py` | Strikes, probabilities, EV and backtest |
| `straddle_garch/costs.py`, `cost_schedule.csv` | Brokerage, taxes and fees |
| `straddle_garch/phase9_improve.py` | Audit and tests of possible improvements; none was kept |
| `straddle_garch/phase11_expiry_events.py`, `event_days.csv` | Tests of expiry-day volatility and event days |
| `straddle_garch/phase12_risk.py` | Tests of stops, hedging, position size and drawdown control |
| `straddle_garch/phase10_paper.py` | Paper trading of these exact rules; cannot place orders |

This document describes research. It is not investment advice, and nothing in this project places orders.
