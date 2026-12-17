"""Phase 6 - sell straddles only while India VIX is falling (idea from a course notebook on S&P 500 options).

Rules, fixed before any result was seen:
  VIX signal   on when India VIX closes below its 5-session average
  Enter        sell 10 lots of the monthly ATM straddle at the close when the signal is on; entries need quality "ok"
  Exit         at the first close where the signal is off; at the latest, expiry settlement or the end of the period
  +garch       enter only if the straddle's IV is above the daily GARCH forecast
  +stops       also exit at a close where the loss reaches 20% or the gain 40% of the premium received
  Main         vix+garch+stops. The other versions show what each part adds.
  Other        an unreliable price is never used: the exit waits for the next usable one. Costs as in Phases 4 and 5.

  python phase6_vix_filter.py            history test (2010 to Sep 2024) and development backtest
  python phase6_vix_filter.py --final    final test: run ONCE, after the rules are agreed

Writes data/trades_vix_<period>.csv
"""
import sys

import numpy as np
import pandas as pd

from phase1_get_data import DATA
from phase4_backtest import BROKERAGE, PERIODS, USABLE, add_pnl, load, schedule, summary
from phase5_hedged import LOTS, add_hedge, hedge_paths

AVERAGE, STOP, TARGET = 5, 0.20, 0.40
BACKTEST_START = "2024-09-26"
VARIANTS = {"vix": (False, False), "vix+stops": (False, True), "vix+garch": (True, False), "vix+garch+stops": (True, True)}
MAIN = "vix+garch+stops"


def vix_table(end):
    v = pd.read_csv(DATA / "clean" / "india_vix_daily.csv", parse_dates=["date"], index_col="date").loc[:end, ["close"]]
    v["falling"] = v.close < v.close.rolling(AVERAGE).mean()
    return v


def simulate(period, data, falling, garch, stops):
    """falling: {date: bool}. Returns one row per trade, in the layout add_pnl expects."""
    nifty, f, atm, px = data
    days = nifty.loc[PERIODS[period][0]:].index
    rows, pos, leaving = [], None, False
    for d in days:
        if pos:
            p = px.get((d, pos["expiry"], pos["strike"]))
            usable = bool(p) and p["quality"] in USABLE
            if usable:
                change = (p["CE"] + p["PE"]) / (pos["call_in"] + pos["put_in"]) - 1
                leaving |= stops and (change >= STOP or change <= -TARGET)
            leaving |= not falling.get(d, False) or d == days[-1]
            if d >= pos["expiry"] and not usable:
                s = nifty.close[d]
                rows.append(pos | dict(exit_date=d, call_out=max(s - pos["strike"], 0.0), put_out=max(pos["strike"] - s, 0.0),
                                       exit_type="settlement"))
                pos = None
            elif usable and (leaving or d >= pos["expiry"]):
                rows.append(pos | dict(exit_date=d, call_out=p["CE"], put_out=p["PE"], exit_type="price"))
                pos = None
            continue                                                  # no new trade on the day one closes
        if d == days[-1] or d not in atm.index or not falling.get(d, False):
            continue
        a = atm.loc[d]
        if a.quality != "ok" or (garch and f.garch_daily[d] >= a.iv):
            continue
        pos, leaving = dict(signal_date=d, entry_date=d, expiry=a.expiry, strike=a.strike, lot=int(a.lot_size), iv=a.iv,
                            call_in=a.call_close, put_in=a.put_close), False
    return pd.DataFrame(rows)


def results(t, data):
    """Unhedged and hedged trades at the same size."""
    plain = add_pnl(t, -1, brokerage=BROKERAGE / LOTS)
    return plain, add_hedge(plain, hedge_paths(t, data))


def history_test(hold):
    """Before the backtest there are no option prices, so approximate a hedged short 1-month straddle held for
    `hold` sessions, in volatility points: the fall in VIX, plus (variance priced in - variance that happened)."""
    nifty = pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date")
    nifty = nifty[nifty.index < BACKTEST_START]
    v = vix_table(nifty.index[-1]).reindex(nifty.index)
    iv = v.close / 100
    happened = (np.log(nifty.close).diff() ** 2).rolling(hold).sum().shift(-hold)
    gain = 100 * ((iv - iv.shift(-hold)) + (iv ** 2 * hold / 252 - happened) / (2 * iv * 21 / 252))
    forecast = pd.read_csv(DATA / "forecast_daily.csv", parse_dates=["date"], index_col="date").garch_daily.reindex(nifty.index)
    x = pd.DataFrame({"gain": gain, "falling": v.falling.astype(float), "rich": (iv > forecast).where(forecast.notna())}).iloc[AVERAGE:]
    return x


def compare(x, on):
    """Mean gain when the condition is on and off, and a t-value that allows for overlapping periods."""
    y = x.dropna(subset=["gain", on]).astype(float)
    g, s = y.gain.to_numpy(), y[on].to_numpy()
    X = np.column_stack([np.ones(len(s)), s])
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ g
    u = X * (g - X @ b)[:, None]
    S = u.T @ u
    for k in range(1, 11):
        c = u[k:].T @ u[:-k]
        S += (1 - k / 11) * (c + c.T)
    return {"sessions": len(y), "share_on": s.mean(), "mean_on": g[s == 1].mean(), "mean_off": g[s == 0].mean(),
            "difference": b[1], "t": b[1] / np.sqrt((inv @ S @ inv)[1, 1])}


def main():
    if sys.argv[1:] not in ([], ["--final"]):
        raise SystemExit(__doc__)
    period = "final" if sys.argv[1:] else "development"
    if period == "development":
        out = {}
        for hold in (1, 5):
            x = history_test(hold)
            out[f"VIX falling, {hold}-day"] = compare(x, "falling")
            out[f"VIX > GARCH, {hold}-day"] = compare(x, "rich")
        print("HISTORY 2010 to Sep 2024: approximate gain from selling, in volatility points")
        print(pd.DataFrame(out).T.round(3).to_string())
    data = load(period)
    falling = vix_table(PERIODS[period][1]).falling.to_dict()
    tables = {}
    for name, (garch, stops) in VARIANTS.items():
        t = simulate(period, data, falling, garch, stops)
        tables[name] = results(t, data)
        if name == MAIN:
            tables[name][1].round(4).to_csv(DATA / f"trades_vix_{period}.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    tables["always_sell (5 days)"] = results(schedule(period, data), data)
    for label, k in (("UNHEDGED", 0), ("HEDGED", 1)):
        r = {n: summary(x[k]) | {"avg_days": (x[k].exit_date - x[k].entry_date).dt.days.mean()} for n, x in tables.items()}
        print(f"\n{label} {period}, {LOTS} lots\n" + pd.DataFrame(r).drop(["bought", "net_rupees"]).round(2).to_string())


if __name__ == "__main__":
    main()
