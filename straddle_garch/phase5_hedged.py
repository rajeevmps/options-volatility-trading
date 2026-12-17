"""Phase 5 - the Phase 4 trades again, delta-hedged every day with same-expiry NIFTY futures.

Hedging removes most of the profit or loss from NIFTY's direction, so the result depends mainly on whether
volatility was higher or lower than the IV paid or received.

Rules, fixed before any result was seen:
  Trades   exactly those of Phase 4 (dates, strikes, buy/sell signals, exits)
  Size     10 lots per trade, because futures only trade in whole lots
  Hedge    set at the entry close, reset at every close, removed at the exit; rounded to whole futures lots
  Delta    Black-76, using that day's own straddle IV (the previous day's if today's price is unreliable)
  Futures  price implied by put-call parity: median over that day's reliable strikes of the same expiry
  Costs    as Phase 4 for options; futures taxes and fees from cost_schedule.csv, plus 0.01% slippage per order

  python phase5_hedged.py            development period only (later data is never loaded)
  python phase5_hedged.py --final    final test: run ONCE, after the rules are agreed

Writes data/trades_hedged_<period>.csv   P&L is in index points per unit of straddle.
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from costs import order_costs
from phase1_clean_data import RISK_FREE, implied_vol
from phase1_get_data import DATA
from phase4_backtest import BROKERAGE, MODELS, USABLE, add_pnl, load, schedule, sides, summary

LOTS = 10
FUT_SLIPPAGE = 0.0001


def years(day, expiry):
    return (expiry - day).days / 365


def futures_prices(px):
    """{(date, expiry): implied futures price}."""
    rows = [(d, e, k + (p["CE"] - p["PE"]) * np.exp(RISK_FREE * years(d, e))) for (d, e, k), p in px.items() if p["quality"] == "ok"]
    return pd.DataFrame(rows, columns=["d", "e", "f"]).groupby(["d", "e"]).f.median().to_dict()


def straddle_delta(f, k, t, iv):
    d1 = (np.log(f / k) + iv * iv * t / 2) / (iv * np.sqrt(t))
    return np.exp(-RISK_FREE * t) * (2 * norm.cdf(d1) - 1)


def hedge_paths(trades, data):
    """For each trade: closes, futures prices and straddle deltas from entry to exit. Same for every strategy."""
    nifty, _, _, px = data
    fut, out = futures_prices(px), []
    for r in trades.itertuples():
        days = nifty.loc[r.entry_date:r.exit_date].index
        prices, deltas, iv = [], [], r.iv
        for d in days:
            t = years(d, r.expiry)
            f = nifty.close[d] if t == 0 else fut[d, r.expiry]        # futures settle on the NIFTY close
            prices.append(f)
            if d == days[-1]:
                break
            p = px.get((d, r.expiry, r.strike))
            if p and p["quality"] in USABLE:
                new = implied_vol(p["CE"], p["PE"], r.strike, t)
                iv = new if np.isfinite(new) else iv
            deltas.append(straddle_delta(f, r.strike, t, iv))
        out.append((days, np.array(prices), np.array(deltas)))
    return out


def add_hedge(t, paths, slippage=FUT_SLIPPAGE):
    """t comes from add_pnl at LOTS size. Adds the futures profit and its costs, per unit of straddle."""
    t = t.copy()
    pnl, cost = [], []
    for r, (days, f, delta) in zip(t.itertuples(), paths):
        held = -np.rint(r.side * delta * LOTS)                        # futures lots; minus = short
        pnl.append((held * np.diff(f)).sum() / LOTS)
        orders = np.diff(np.r_[0, held, 0])
        c = 0.0
        for d, price, n in zip(days, f, orders):
            if n == 0 or (d == r.expiry and d == days[-1]):           # settled at expiry, no order
                continue
            qty = abs(n) * r.lot
            c += order_costs(d.date(), "BUY" if n > 0 else "SELL", price, qty, BROKERAGE, "futures")["total"] + slippage * price * qty
        cost.append(c / (LOTS * r.lot))
    t["option_gross"], t["hedge_gross"], t["hedge_cost"] = t.gross, pnl, cost
    t["gross"] = t.option_gross + t.hedge_gross
    t["cost"] = t.cost + t.hedge_cost
    t["net"] = t.gross - t.cost
    t["net_rupees"] = t.net * t.lot * LOTS
    return t


def main():
    if sys.argv[1:] not in ([], ["--final"]):
        raise SystemExit(__doc__)
    period = "final" if sys.argv[1:] else "development"
    data = load(period)
    base = schedule(period, data)
    paths = hedge_paths(base, data)
    plain, hedged = {}, {}
    for name in MODELS + ["always_sell", "always_buy"]:
        t = add_pnl(base, sides(base, data[1], name), brokerage=BROKERAGE / LOTS)
        h = add_hedge(t, paths)
        plain[name], hedged[name] = summary(t), summary(h)
        plain[name]["sd_per_trade"], hedged[name]["sd_per_trade"] = t.net.std(), h.net.std()
        if name == MODELS[0]:
            h.round(4).to_csv(DATA / f"trades_hedged_{period}.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{period}: {base.entry_date.min().date()} -> {base.exit_date.max().date()}, {LOTS} lots")
    print("\nHEDGED\n" + pd.DataFrame(hedged).round(2).to_string())
    keep = ["gross_pts", "cost_pts", "net_pts", "per_trade", "sd_per_trade", "max_drawdown"]
    print("\nUNHEDGED, same size\n" + pd.DataFrame(plain).loc[keep].round(2).to_string())


if __name__ == "__main__":
    main()
