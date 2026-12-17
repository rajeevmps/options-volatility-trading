# Data dictionary

Source: Upstox API. Built by `phase1_get_data.py` (download) and `phase1_clean_data.py` (clean). Raw files are in `../raw/`.
Dates are YYYY-MM-DD in IST. Prices are in index points / rupees per unit. IV is an annual decimal (0.13 = 13%).

## nifty_daily.csv - one row per session
| Column | Meaning |
|---|---|
| date, open, high, low, close | NIFTY 50 index |
| session_type | `full`; `short` = confirmed with 1-minute data; `short_assumed` = Muhurat or Saturday test session before 2022, length not confirmed |

## india_vix_daily.csv - one row per session
India VIX open, high, low and close, in percent (13 = 13% a year).

## options_eod.csv - one row per contract per day (every strike the strategy could hold)
| Column | Meaning |
|---|---|
| date, expiry, strike, option_type | Contract; CE = call, PE = put; monthly expiries only |
| open, high, low, close, volume, open_interest | Volume and open interest in units, not lots |
| lot_size | From the contract's own record |
| close_source | `official` = exchange close; `vwap_30min` = computed from the last 30 minutes of 1-minute data because Upstox gave only a last traded price; `last_trade` = no trade in those 30 minutes |
| quality | `ok`; `thin` = under 100 lots in a leg; `stale` = a leg did not trade; `parity_break` = call and put prices disagree with that day's other strikes by over 0.5%; `one_leg` = only one side has a price |
| instrument_key | Upstox identifier |

## atm_straddle_daily.csv - one row per session: the straddle the strategy would look at
The strike is nearest to the NIFTY close. The expiry is the nearest monthly with at least 5 sessions left.
`iv` uses the forward implied by put-call parity and Black-76 with a 6.5% interest rate (assumption), so call and put IV are equal.
`quality` is as above, plus `missing` = Upstox has no price. **Only trade rows where quality is `ok`.**

## Known limits
- Upstox's expired options start in October 2024, and it has no prices for the December 2024 expiry.
- These are closing prices with no bid/ask, so real fills will be worse. Phase 4 must include costs and slippage.
- Official option closes are 30-minute averages, not prices anyone could trade at exactly.

## Checks
| Check | Result | Count / value |
|---|---|---|
| NIFTY: duplicate dates | PASS | 0 |
| NIFTY: missing or non-positive prices | PASS | 0 |
| NIFTY: high/low inconsistent with open/close | PASS | 0 |
| NIFTY: weekdays without data since 2023 that are not NSE holidays | PASS | 0 |
| NIFTY: weekdays without data before 2023 (Upstox has no holiday list for these years) | info | 177 |
| NIFTY: short sessions (flagged) | info | 26 |
| India VIX: duplicate dates or non-positive closes | PASS | 0 |
| India VIX: NIFTY sessions without a VIX value | info | 10 |
| Options: duplicate contract-days | PASS | 0 |
| Options: missing or non-positive prices | PASS | 0 |
| Options: dates that are not NIFTY sessions | PASS | 0 |
| Options: dates after expiry | PASS | 0 |
| Options: more than one lot size in an expiry | PASS | 0 |
| Options: high below low | PASS | 0 |
| Options: traded days with close outside the day's high-low | info | 0 of 17057 |
| Options: close_source | info | {'official': 15031, 'vwap_30min': 2060, 'last_trade': 54} |
| Options: computed 30-min close vs official close, same contract-day (median / 95th pct gap) | info | 0.11% / 1.65% (n=539) |
| Options: quality | info | {'ok': 14968, 'thin': 1768, 'one_leg': 197, 'stale': 168, 'parity_break': 44} |
| Straddles: duplicate dates | PASS | 0 |
| Straddles: ok days without IV | PASS | 0 |
| Straddles: quality | info | {'ok': 506, 'missing': 19, 'thin': 3, 'stale': 1, 'one_leg': 1} |
| Straddles: quality of the same strike 5 sessions after each ok day | info | {'ok': 490, 'thin': 13, 'stale': 2, 'parity_break': 1} |
| Straddles: IV min / median / max | info | 8.0% / 12.8% / 28.7% |

## Files
| File | Rows | SHA-256 |
|---|---|---|
| nifty_daily.csv | 4207 | `37ae303f9b8bb72cb4a0a81daee342cd32641e5e7dfe829a595d250b1d074b06` |
| india_vix_daily.csv | 4197 | `35b9ca5fc6468d561c42f1f41cd0208499d8492e24147d3ce6c8cbd3bb92f76c` |
| options_eod.csv | 17145 | `412c3e2767cbfd9a6ffa0a1f48905a05be0da9f22dea2d83a66182d65d0f9b63` |
| atm_straddle_daily.csv | 530 | `1423e69a599c475dcd5d2307002f93f1458354848c6d6f2d3675e48fb191431b` |
