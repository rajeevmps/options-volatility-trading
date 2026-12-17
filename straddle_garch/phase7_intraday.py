"""Phase 7 - intraday short straddle on 1-minute data. Nothing is held overnight.

Rules, fixed before any result was seen:
  Contract   nearest weekly expiry, strike nearest to NIFTY at the 09:19 close
  Entry      decided on the 09:19 close, filled at the 09:20 open (first bar where both legs trade, latest 09:25)
  Exit       filled at the 15:15 open
  +garch     sell only if the straddle's implied variance to expiry is above the GARCH forecast made at the previous close
  +stop      buy back a leg once its price reaches 30% above entry; the other leg stays open until 15:15.
             Filled at the stop price, or at the bar's open if it gapped past it
  Main       garch+stop. The other versions show what each part adds.
  Size       10 lots. Costs: brokerage, taxes and fees from cost_schedule.csv; slippage 0.5% of premium per order,
             at least 0.05, doubled on stop orders
  Period     development: 1 Oct 2024 to 29 May 2026

FINAL TEST, fixed and published on 17 Dec 2026 before its data was downloaded:
  Candidate  sell+garch (no stop), exactly as above. It was chosen after seeing the development results.
  Period     1 Jun 2026 to 15 Dec 2026, run once
  Verdict    net points after costs, 10 lots. Zero or less: dropped. Above zero: not proof, next step is paper trading.
  The other versions are printed for context only and cannot replace the candidate.

  python phase7_intraday.py            development period
  python phase7_intraday.py --final    final test; refuses to run twice

Reads  data/raw/intraday/, data/clean/nifty_daily.csv, data/volatility_daily.csv
Writes data/trades_intraday_<period>.csv   P&L in index points per unit
"""
import json
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from costs import order_costs
from phase1_clean_data import implied_vol
from phase1_get_data import DATA
from phase2_volatility import WINDOW
from phase3_garch import BACKTEST_START, fit
from phase4_backtest import BROKERAGE
from phase7_get_intraday import INTRADAY, option_file, plan

LOTS, STOP, SLIPPAGE, TICK = 10, 0.30, 0.005, 0.05
ENTRY, ENTRY_LATEST, EXIT = "09:20", "09:25", "15:15"
VARIANTS = {"sell": (False, None), "sell+stop": (False, STOP), "sell+garch": (True, None), "sell+garch+stop": (True, STOP)}
MAIN = "sell+garch+stop"
CANDIDATE = "sell+garch"


@lru_cache(maxsize=None)
def contract_days(expiry, strike, side):
    """{date: [(hh:mm, open, high, low, close), ...]} in time order."""
    out = {}
    for c in sorted(json.loads(option_file(expiry, strike, side).read_text())["candles"]):
        out.setdefault(c[0][:10], []).append((c[0][11:16], c[1], c[2], c[3], c[4]))
    return out


def day_share(nifty):
    """Share of a day's variance that falls between open and close, measured before the backtest period."""
    n = nifty[nifty.index < BACKTEST_START]
    day, night = np.log(n.close / n.open), np.log(n.open / n.close.shift(1))
    return (day ** 2).mean() / ((day ** 2).mean() + (night ** 2).mean())


def load_days(period="development"):
    """One row per session with entry prices, implied and forecast volatility. Returns the table and skipped sessions."""
    nifty = pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date")
    average = pd.read_csv(DATA / "volatility_daily.csv", parse_dates=["date"], index_col="date").average
    share, c, rows, skipped = day_share(nifty), nifty.close.to_numpy(), [], []
    lots = {f.stem: json.loads(f.read_text())[0]["lot_size"] for f in (INTRADAY / "contracts").glob("*.json")}
    for r in plan(period)[0].itertuples():
        bars = [{b[0]: b for b in contract_days(r.expiry, r.strike, s).get(r.date, [])} for s in ("CE", "PE")]
        t = next((m for m in sorted(bars[0]) if ENTRY <= m <= ENTRY_LATEST and m in bars[1]), None)
        if t is None:
            skipped.append(r.date)
            continue
        i = nifty.index.get_loc(pd.Timestamp(r.date))
        v = average.iloc[average.index.get_loc(nifty.index[i - 1])] ** 2 / 252
        a, b, h1 = fit(np.diff(np.log(c[i - WINDOW:i])), v)                   # closes up to the previous session
        left = nifty.index[i:].searchsorted(pd.Timestamp(r.expiry), side="right")   # sessions left, today included
        h = v + (h1 - v) * (a + b) ** np.arange(left)
        years = (share + left - 1) / 252
        decide = [next((x[4] for x in reversed(list(d.values())) if x[0] < ENTRY), np.nan) for d in bars]   # 09:19 closes
        rows.append(dict(date=r.date, expiry=r.expiry, strike=r.strike, lot=lots[r.expiry], sessions_left=left, entry_time=t,
                         call_in=bars[0][t][1], put_in=bars[1][t][1], iv=implied_vol(*decide, r.strike, years),
                         forecast=np.sqrt((h[0] * share + h[1:].sum()) / years)))
    return pd.DataFrame(rows), skipped


def close_leg(bars, entry_time, entry, stop, exit_time):
    """(exit time, price before slippage, stopped?) for one short leg."""
    level = np.inf if stop is None else entry * (1 + stop)
    for t, o, h, _, close in bars:
        if t < entry_time:
            continue
        if t >= exit_time:
            return t, o, False
        if h >= level:
            return t, level if t == entry_time else max(o, level), True
    return t, close, False                                      # no bar at or after the exit time: last traded price


def run(days, garch, stop, side=-1, slippage=SLIPPAGE, exit_time=EXIT, brokerage=BROKERAGE, lots=LOTS):
    """side -1 sells the straddle, +1 buys it (no stop). One row per trade."""
    rows = []
    for r in days.itertuples():
        if garch and not r.iv > r.forecast:
            continue
        d, qty, gross, cost, stops = pd.Timestamp(r.date).date(), r.lot * lots, 0.0, 0.0, 0
        for name, entry in (("CE", r.call_in), ("PE", r.put_in)):
            _, out, hit = close_leg(contract_days(r.expiry, r.strike, name)[r.date], r.entry_time, entry, stop, exit_time)
            slip = max(entry * slippage, TICK) + max(out * slippage, TICK) * (2 if hit else 1) if slippage else 0.0
            first, last = ("SELL", "BUY") if side < 0 else ("BUY", "SELL")
            fees = order_costs(d, first, entry, qty, brokerage)["total"] + order_costs(d, last, out, qty, brokerage)["total"]
            gross += side * (out - entry)
            cost += slip + fees / qty
            stops += hit
        rows.append((r.date, r.expiry, r.strike, r.lot, r.sessions_left, r.iv, r.forecast, r.call_in + r.put_in, stops, gross, cost))
    t = pd.DataFrame(rows, columns=["date", "expiry", "strike", "lot", "sessions_left", "iv", "forecast", "premium", "stops",
                                    "gross", "cost"])
    t["net"] = t.gross - t.cost
    return t


def summary(t, sessions):
    daily = np.r_[t.net.to_numpy(), np.zeros(sessions - len(t))]            # days without a trade count as zero
    eq = np.r_[0, t.net.cumsum()]
    boot = np.random.default_rng(0).choice(t.net.to_numpy(), (10000, len(t))).mean(axis=1)
    return {"trades": len(t), "gross_pts": t.gross.sum(), "cost_pts": t.cost.sum(), "net_pts": t.net.sum(),
            "per_trade": t.net.mean(), "ci95_low": np.quantile(boot, .025), "ci95_high": np.quantile(boot, .975),
            "net_rupees_1_lot": (t.net * t.lot).sum(), "win_%": 100 * (t.net > 0).mean(),
            "profit_factor": t.net[t.net > 0].sum() / -t.net[t.net <= 0].sum(), "sharpe": daily.mean() / daily.std(ddof=1) * 252 ** .5,
            "max_drawdown": (np.maximum.accumulate(eq) - eq).max(), "worst_day": t.net.min(),
            "days_with_stop_%": 100 * (t.stops > 0).mean()}


def main():
    period = "final" if "--final" in sys.argv[1:] else "development"
    saved, output = (CANDIDATE if period == "final" else MAIN), DATA / f"trades_intraday_{period}.csv"
    if period == "final" and output.exists():
        raise SystemExit("The final test has already been run. Its result stands.")
    days, skipped = load_days(period)
    print(f"{len(days)} sessions, {days.date.min()} -> {days.date.max()}; skipped, no option prices: {len(skipped)} {skipped[:8]}")
    print(f"IV above forecast on {(days.iv > days.forecast).mean():.0%} of sessions; IV missing: {days.iv.isna().sum()}")
    out = {}
    for name, (garch, stop) in VARIANTS.items():
        t = run(days, garch, stop)
        out[name] = summary(t, len(days))
        if name == saved:
            t.round(4).to_csv(output, index=False, lineterminator="\n")
    out["buy"] = summary(run(days, False, None, side=1), len(days))
    print(f"\n{period} period, {LOTS} lots\n" + pd.DataFrame(out).round(2).to_string())


if __name__ == "__main__":
    main()
