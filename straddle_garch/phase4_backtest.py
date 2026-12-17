"""Phase 4 - backtest: buy the monthly ATM straddle when forecast > IV, sell it when forecast < IV.

Rules, fixed before any result was seen:
  Signal   the day's forecast against the day's straddle IV, both at the close
  Entry    same close, 1 lot, only if that straddle's quality is "ok"
  Exit     close 5 sessions later, same strike. If that price is unreliable, the next usable one (latest: expiry settlement)
  Overlap  one position at a time; a new trade may open at the close where the last one ended
  Costs    brokerage, taxes and fees from cost_schedule.csv, plus slippage of 0.5% of premium on every order
  Periods  development: entries from 2024-10-01, exits by 2026-05-29. Final test: entries from 2026-06-01

  python phase4_backtest.py            development period only (later data is never loaded)
  python phase4_backtest.py --final    final test: run ONCE, after the rules are agreed

Writes data/trades_<period>.csv   P&L is in index points per unit and in rupees for 1 lot.
"""
import sys

import numpy as np
import pandas as pd

from costs import order_costs
from phase1_get_data import DATA

HOLD = 5
SLIPPAGE = 0.005
BROKERAGE = 30.0                        # Rs per order
PERIODS = {"development": ("2024-10-01", "2026-05-29"), "final": ("2026-06-01", "2026-12-31")}
USABLE = {"ok", "thin"}                 # prices good enough to close a trade; entries need "ok"
MODELS = ["garch_daily", "garch_monthly", "last_21_days"]


def load(period):
    """Everything needed, cut off at the end of the period."""
    end = pd.Timestamp(PERIODS[period][1])
    nifty = pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date").loc[:end]
    f = pd.read_csv(DATA / "forecast_daily.csv", parse_dates=["date"], index_col="date").loc[:end]
    f["last_21_days"] = np.sqrt((np.log(nifty.close).diff() ** 2).rolling(21).mean() * 252)
    atm = pd.read_csv(DATA / "clean" / "atm_straddle_daily.csv", parse_dates=["date", "expiry"], index_col="date").loc[:end]
    o = pd.read_csv(DATA / "clean" / "options_eod.csv", parse_dates=["date", "expiry"])
    o = o[o.date <= end]
    px = o.pivot(index=["date", "expiry", "strike"], columns="option_type", values="close")
    px["quality"] = o.groupby(["date", "expiry", "strike"]).quality.first()
    return nifty, f, atm, px.to_dict("index")


def find_exit(days, i, expiry, strike, px, nifty):
    """First session from i + HOLD with a usable price for both legs; at expiry, settle on the NIFTY close."""
    for d in days[i + HOLD:]:
        p = px.get((d, expiry, strike))
        if p and p["quality"] in USABLE:
            return d, p["CE"], p["PE"], "price"
        if d >= expiry:
            s = nifty.close[d]
            return d, max(s - strike, 0.0), max(strike - s, 0.0), "settlement"
    return None


def schedule(period, data, offset=0, delay=0):
    """The trades every strategy shares: dates, contract and prices. Only the direction differs between strategies."""
    nifty, _, atm, px = data
    days = nifty.index
    i = days.searchsorted(pd.Timestamp(PERIODS[period][0])) + offset
    rows = []
    while i + HOLD < len(days) and days[i] <= atm.index[-1]:
        a = atm.loc[days[i]]
        entry = px.get((days[i + delay], a.expiry, a.strike))
        ex = find_exit(days, i, a.expiry, a.strike, px, nifty) if a.quality == "ok" else None
        if ex is None or not entry or entry["quality"] not in USABLE:
            i += 1
            continue
        rows.append(dict(signal_date=days[i], entry_date=days[i + delay], exit_date=ex[0], expiry=a.expiry, strike=a.strike,
                         lot=int(a.lot_size), iv=a.iv, call_in=entry["CE"], put_in=entry["PE"], call_out=ex[1], put_out=ex[2],
                         exit_type=ex[3]))
        i = days.get_loc(ex[0])
    return pd.DataFrame(rows)


def add_pnl(t, side, slippage=SLIPPAGE, brokerage=BROKERAGE):
    """side: +1 buy, -1 sell. Points per unit, and rupees for 1 lot."""
    t = t.copy()
    t["side"] = side
    t["gross"] = t.side * (t.call_out + t.put_out - t.call_in - t.put_in)
    cost = []
    for r in t.itertuples():
        first, last = ("BUY", "SELL") if r.side > 0 else ("SELL", "BUY")
        c = slippage * (r.call_in + r.put_in + (r.call_out + r.put_out) * (r.exit_type == "price"))
        for day, act, prices in ((r.entry_date, first, (r.call_in, r.put_in)), (r.exit_date, last, (r.call_out, r.put_out))):
            if day == r.exit_date and r.exit_type == "settlement":
                continue                                     # no closing order is sent
            c += sum(order_costs(day.date(), act, p, r.lot, brokerage)["total"] for p in prices) / r.lot
        cost.append(c)
    t["cost"] = cost
    t["net"] = t.gross - t.cost
    t["net_rupees"] = t.net * t.lot
    return t


def sides(t, f, name):
    if name == "always_sell":
        return np.full(len(t), -1)
    if name == "always_buy":
        return np.full(len(t), 1)
    return np.where(f[name].reindex(t.signal_date).to_numpy() > t.iv.to_numpy(), 1, -1)


def summary(t):
    win, loss = t.net[t.net > 0], t.net[t.net <= 0]
    eq = np.r_[0, t.net.cumsum()]
    g = np.random.default_rng(0)
    boot = g.choice(t.net.to_numpy(), (10000, len(t))).mean(axis=1)
    return {"trades": len(t), "bought": int((t.side > 0).sum()), "gross_pts": t.gross.sum(), "cost_pts": t.cost.sum(),
            "net_pts": t.net.sum(), "net_rupees": t.net_rupees.sum(), "win_%": 100 * len(win) / len(t), "avg_win": win.mean(),
            "avg_loss": loss.mean(), "profit_factor": win.sum() / -loss.sum(), "per_trade": t.net.mean(),
            "ci95_low": np.quantile(boot, .025), "ci95_high": np.quantile(boot, .975),
            "max_drawdown": (np.maximum.accumulate(eq) - eq).max()}


def main():
    if sys.argv[1:] not in ([], ["--final"]):
        raise SystemExit(__doc__)
    period = "final" if sys.argv[1:] else "development"
    data = load(period)
    base = schedule(period, data)
    res = {}
    for name in MODELS + ["always_sell", "always_buy"]:
        t = add_pnl(base, sides(base, data[1], name))
        res[name] = summary(t)
        if name == MODELS[0]:
            t.assign(forecast=data[1][name].reindex(t.signal_date).to_numpy()).round(4).to_csv(
                DATA / f"trades_{period}.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{period}: {base.entry_date.min().date()} -> {base.exit_date.max().date()}, exits {base.exit_type.value_counts().to_dict()}")
    print(pd.DataFrame(res).round(2).to_string())


if __name__ == "__main__":
    main()
