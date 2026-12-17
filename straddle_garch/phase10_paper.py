"""Phase 10 - paper trading of the frozen baseline (git tag baseline-v1). It only reads prices. It cannot place orders.

  python phase10_paper.py open      start between 09:00 and 09:20. Waits for 09:20, then records the decision
  python phase10_paper.py close     start before 15:15. Waits for 15:15, then records the exit
  python phase10_paper.py report    results so far against the plan below

To see the position size for your capital, add it in rupees: python phase10_paper.py open 1000000

Run open and close on EVERY trading day, also when there is no trade. Tokens: same as phase1_get_data.py.
Each day is saved once in data/paper/<date>.json with bid, ask and 1-minute prices of all six options. A decision can't
be made after 09:25 or overwritten.

PLAN, fixed on 17 Dec 2026 before the first paper trade. The 64 backtest trades do not count.
  Result    points per unit after costs at 10 lots, buying at the ask and selling at the bid seen on the screen.
            If a quote is missing: the 1-minute price with the slippage assumption doubled
  Minimum   5 points a trade; less is not worth the risk
  Reject    after 60, 100, 150 or 200 trades, if the one-sided 90% upper limit of the average is below 5 points;
            or at any time, if the drawdown passes 1,250 points
  Accept    only at 260 trades, if all hold: average at least 5 points; one-sided 97.5% lower limit above zero; profit
            still positive without the best five trades. Otherwise reject
  Chance of passing, simulated: about 2% if the true edge is zero, 17% at 5 points, 49% at 10, 74% at 13.6.
  Any rule change is a new strategy and starts again from zero trades.

NO-EVENTS VERSION, added 17 Dec 2026, also before the first paper trade, at the user's request: the same trades without
the days in event_days.csv (RBI policy, Budget, general election, session after a US Fed decision). It is reported next
to the baseline under the same plan. Two versions mean two chances to pass by luck, so both use a 97.5% lower
limit at 260 trades instead of 95%. Keep event_days.csv up to date: RBI dates after Feb 2027 are not in it.

POSITION SIZE (chosen in phase12_risk.py): 1% of capital at risk on each trade's maximum loss; half of that while the
paper account is 5% below its peak, a quarter while 10% below. It does not change the points result or the verdict.
"""
import datetime as dt
import json
import shutil
import sys
import time

import numpy as np
import pandas as pd

import phase1_get_data as up
import phase8_day_sd as sdm
from costs import order_costs
from phase1_get_data import DATA, NIFTY, STRIKE_STEP, VIX, q
from phase4_backtest import BROKERAGE
from phase7_intraday import ENTRY, ENTRY_LATEST, EXIT, LOTS, SLIPPAGE, TICK, day_share
from phase8_ev_strategy import STRUCTURES, black, leg_cost, leg_iv

RISK = 0.01
PAPER, LIVE = DATA / "paper", DATA / "live"
LEGS = (("PE", -2), ("PE", -1), ("PE", 0), ("CE", 0), ("CE", 1), ("CE", 2))
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def now():
    return dt.datetime.now(IST)


def wait_until(hms):
    while (left := (dt.datetime.combine(now().date(), dt.time.fromisoformat(hms), IST) - now()).total_seconds()) > 0:
        time.sleep(min(left, 5))


# ------------------------------------------------------------------ data
def update_history(today):
    """Research data plus every finished session since, in data/live/. The research files are not changed."""
    (LIVE / "clean").mkdir(parents=True, exist_ok=True)
    (LIVE / "nifty").mkdir(exist_ok=True)
    for f in (sdm.INTRADAY / "nifty").glob("*.json"):
        if not (LIVE / "nifty" / f.name).exists():
            shutil.copy(f, LIVE / "nifty" / f.name)
    last = max(c[0][:10] for c in json.loads(max((sdm.INTRADAY / "nifty").glob("*.json")).read_text())["candles"])
    start, end = pd.Timestamp(last) + pd.Timedelta(days=1), pd.Timestamp(today) - pd.Timedelta(days=1)
    bars = {}
    for m in pd.period_range(start, end, freq="M") if start <= end else []:
        a, b = max(m.start_time, start).date(), min(m.end_time, end).date()
        got = up.get(f"/v3/historical-candle/{q(NIFTY)}/minutes/1/{b}/{a}")
        (LIVE / "nifty" / f"{m}_live.json").write_text(json.dumps(got))
        for c in got["candles"]:
            bars[c[0][:10]] = bars.get(c[0][:10], 0) + 1
    n = pd.read_csv(DATA / "clean" / "nifty_daily.csv", index_col="date")
    v = pd.read_csv(DATA / "clean" / "india_vix_daily.csv", index_col="date")
    for name, key, old in (("nifty_daily", NIFTY, n), ("india_vix_daily", VIX, v)):
        rows = {}
        if start <= end:
            for c in up.get(f"/v3/historical-candle/{q(key)}/days/1/{end.date()}/{old.index[-1]}")["candles"]:
                if old.index[-1] < c[0][:10] < today:
                    rows[c[0][:10]] = dict(zip(("open", "high", "low", "close"), c[1:5]))
                    if name == "nifty_daily":
                        rows[c[0][:10]]["session_type"] = "full" if bars.get(c[0][:10], 0) >= 370 else "short"
        new = pd.DataFrame.from_dict(rows, orient="index", columns=old.columns).sort_index()
        full = pd.concat([old[old.index < today], new]) if len(new) else old[old.index < today]
        full.index.name = "date"
        full.to_csv(LIVE / "clean" / f"{name}.csv")


def forecast(today, opening):
    """Forecast SD of today's 09:20 to 15:15 move and the z-scores of all earlier days, by the Phase 8 code."""
    n = pd.read_csv(LIVE / "clean" / "nifty_daily.csv", index_col="date")
    v = pd.read_csv(LIVE / "clean" / "india_vix_daily.csv", index_col="date")
    if v.index[-1] != n.index[-1]:
        raise SystemExit(f"India VIX ends {v.index[-1]}, NIFTY {n.index[-1]}: no signal today")
    sdm_data, sdm_intraday = sdm.DATA, sdm.INTRADAY
    v.loc[today] = np.nan                                  # so that "the previous VIX" is yesterday's
    v.to_csv(LIVE / "clean" / "india_vix_daily.csv")
    try:
        sdm.DATA, sdm.INTRADAY = LIVE, LIVE
        s = sdm.sessions()
        s = s[s.index < today].copy()
        full = n.index[n.session_type == "full"][-1]
        if s.index[-1] != full:
            raise SystemExit(f"1-minute NIFTY data ends {s.index[-1]}, expected {full}: no signal today")
        s.loc[today, "gap"] = np.log(opening / n.close.iloc[-1])
        var = sdm.walk_forward(s, sdm.features(s))
    finally:
        sdm.DATA, sdm.INTRADAY = sdm_data, sdm_intraday
    sd = np.sqrt(var).round(8)
    z = (s.move.round(8) / sd).dropna()
    return float(sd[today]), z.to_numpy()


def strikes(spot, sd):
    k = {z: int((spot * (1 + z * sd) / STRIKE_STEP + 0.5) // 1 * STRIKE_STEP) for z in (-2, -1, 0, 1, 2)}
    k[-1], k[1] = min(k[-1], k[0] - STRIKE_STEP), max(k[1], k[0] + STRIKE_STEP)
    k[-2], k[2] = min(k[-2], k[-1] - STRIKE_STEP), max(k[2], k[1] + STRIKE_STEP)
    return k


def decide(day, k, seen, sd, z, left, lot, share):
    """Expected value of both structures at the 09:19 close. seen: {(side, z): price}."""
    t_in, t_out = (share * 370 / 375 + left - 1) / 252, (share * 15 / 375 + left - 1) / 252
    fwd, out = k[0] + seen["CE", 0] - seen["PE", 0], {}
    for name, parts in STRUCTURES.items():
        pnl, cost = np.zeros(len(z)), 0.0
        for sign, side, zz in parts:
            p = seen[side, zz]
            later = black(fwd * np.exp(z * sd), k[zz], t_out, leg_iv(p, fwd, k[zz], t_in, side), side)
            pnl += sign * (later - p)
            cost += leg_cost(day, sign, p, later.mean(), lot * LOTS)
        out[name] = {"ev": float(pnl.mean() - cost), "p_win": float((pnl > cost).mean())}
    best = max(out, key=lambda s: out[s]["ev"])
    return out, best if out[best]["ev"] > 0 else None


def candles(key):
    return {c[0][11:16]: c for c in up.get(f"/v3/historical-candle/intraday/{q(key)}/minutes/1")["candles"]}


def quotes(keys):
    """Best bid and ask with quantities, by instrument key."""
    got = {v["instrument_token"]: v for v in up.get("/v2/market-quote/quotes?instrument_key=" + q(",".join(keys))).values()}
    out = {}
    for k in keys:
        d = got.get(k, {}).get("depth", {})
        side = {s: next(({"price": x["price"], "quantity": x["quantity"]} for x in d.get(s, []) if x["price"] > 0), None) for s in ("buy", "sell")}
        out[k] = {"bid": side["buy"], "ask": side["sell"], "time": str(now())}
    return out


def event_on(today, previous):
    """Name of today's event, or None. previous: the last session before today."""
    for r in pd.read_csv(up.HERE / "event_days.csv").itertuples():
        if (r.session == "same" and r.date == today) or (r.session == "next" and previous <= r.date < today):
            return r.event
    return None


def closed(day):
    """True if NSE has no normal session on this date."""
    if day.weekday() >= 5:
        return True
    return any(h["holiday_type"] != "SETTLEMENT_HOLIDAY" and ("NSE" in h["closed_exchanges"] or h["holiday_type"] == "SPECIAL_TIMING")
               for h in up.get(f"/v2/market/holidays/{day}") or [])


def size_now():
    """Share of capital to risk on the next trade, after the drawdown control, from the closed paper trades."""
    cap = peak = 1.0
    risk = lambda: RISK * (0.25 if cap <= 0.90 * peak else 0.5 if cap <= 0.95 * peak else 1.0)
    for f in sorted(PAPER.glob("*.json")):
        r = result(json.loads(f.read_text()))
        if r:
            cap *= 1 + risk() * r["net"] / r["max_loss"]
            peak = max(peak, cap)
    return risk(), 1 - cap / peak


def max_loss(rec):
    """Points lost per unit if NIFTY ends beyond the bought strikes, at the 09:19 prices."""
    legs = {(g["side"], g["z"]): g for g in rec["legs"]}
    parts = STRUCTURES[rec["trade"]]
    credit = -sum(s * legs[side, z]["seen"] for s, side, z in parts)
    k = [legs[side, z]["strike"] for _, side, z in parts]                # bought put, sold put, sold call, bought call
    return max(k[1] - k[0], k[3] - k[2]) - credit


# ------------------------------------------------------------------ steps
def open_day(capital=None):
    day = now().date()
    today, file = str(day), PAPER / f"{day}.json"
    if file.exists():
        raise SystemExit(f"{today} is already recorded")
    if now().strftime("%H:%M") > ENTRY_LATEST:
        raise SystemExit("too late: the decision must be made by 09:25")
    if closed(day):
        raise SystemExit(f"{today}: no normal NSE session")
    update_history(today)
    event = event_on(today, pd.read_csv(LIVE / "clean" / "nifty_daily.csv").date.iloc[-1])
    con = up.get(f"/v2/option/contract?instrument_key={q(NIFTY)}")
    expiry = min(c["expiry"] for c in con if c["expiry"] >= today)
    con = {(int(c["strike_price"]), c["instrument_type"]): c for c in con if c["expiry"] == expiry}
    ahead = [day + dt.timedelta(days=i) for i in range(1, (dt.date.fromisoformat(expiry) - day).days + 1)]
    left = 1 + sum(not closed(d) for d in ahead)
    share = day_share(pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date"))
    wait_until("09:16:05")                                 # the 09:15 candle is complete
    first = candles(NIFTY)
    if "09:15" not in first:
        raise SystemExit("NIFTY's 09:15 price is missing: no signal today")
    opening = first["09:15"][1]
    sd, z = forecast(today, opening)                       # slow part, done before 09:20
    print(f"ready: expiry {expiry}, {left} session(s) left, SD {sd:.3%}. Waiting for 09:20", flush=True)
    wait_until("09:20:02")
    for _ in range(10):
        bars = candles(NIFTY)
        if "09:19" in bars:
            break
        time.sleep(2)
    if "09:19" not in bars or bars["09:15"][1] != opening:
        raise SystemExit("NIFTY's 09:15 to 09:19 prices are missing or were revised: no signal today")
    spot = bars["09:19"][4]
    k = strikes(spot, sd)
    key = {(s, zz): con[k[zz], s]["instrument_key"] for s, zz in LEGS}
    seen = {}
    for leg, ik in key.items():
        b = {m: c for m, c in candles(ik).items() if m < ENTRY}
        if not b:
            raise SystemExit(f"no price before 09:20 for {leg}: no signal today")
        seen[leg] = b[max(b)][4]
    lot = int(con[k[0], "CE"]["lot_size"])
    ev, trade = decide(day, k, seen, sd, z, left, lot, share)
    book = quotes(list(key.values()))
    if now().strftime("%H:%M") > ENTRY_LATEST:
        raise SystemExit("too late: the decision was not ready by 09:25")
    rec = {"date": today, "decided_at": str(now()), "expiry": expiry, "left": left, "lot": lot, "spot": spot, "sd": sd, "n_z": len(z),
           "event": event, "ev": ev, "trade": trade, "legs": [{"side": s, "z": zz, "strike": k[zz], "key": key[s, zz], "seen": seen[s, zz],
                                               "entry_quote": book[key[s, zz]]} for s, zz in LEGS]}
    PAPER.mkdir(exist_ok=True)
    with open(file, "x") as f:
        json.dump(rec, f, indent=1)
    print(f"{today}  NIFTY {spot}  SD {spot * sd:.0f} points")
    for name, e in ev.items():
        print(f"  {name:6s} expected value {e['ev']:+.1f} points, chance of profit {e['p_win']:.0%}")
    print(f"  {'PAPER TRADE: ' + trade if trade else 'NO TRADE'}")
    if trade:
        one, (risk, down) = max_loss(rec) * lot, size_now()
        print(f"  maximum loss Rs {one:,.0f} a lot plus costs. Size: risk {risk:.2%} of capital" + (f" (paper account {down:.1%} below its peak)" if down > 0 else ""))
        if capital:
            n = int(capital * risk // one)
            print(f"  with Rs {capital:,.0f}: " + (f"{n} lot(s), maximum loss Rs {n * one:,.0f} plus costs" if n else "0 lots. One lot is too large for this capital"))
        else:
            print(f"  one lot needs capital of Rs {one / risk:,.0f}")
    if event:
        print(f"  EVENT DAY ({event}): the no-events version does not trade today")
    for s, side, zz in STRUCTURES.get(trade, ()):
        print(f"    {'buy ' if s > 0 else 'sell'} {k[zz]} {side}")


def close_day():
    file = PAPER / f"{now().date()}.json"
    if not file.exists():
        raise SystemExit("no decision was recorded this morning")
    rec = json.loads(file.read_text())
    if "closed_at" in rec:
        raise SystemExit("already closed")
    wait_until("15:15:01")
    on_time = now().strftime("%H:%M") <= "15:17"
    book = quotes([g["key"] for g in rec["legs"]]) if on_time else {}
    wait_until("15:16:05")
    for g in rec["legs"]:
        b = candles(g["key"])
        g["exit_quote"] = book.get(g["key"])
        g["minutes"] = {m: [b[m][1], b[m][4]] for m in sorted(b)}        # open and close, to judge stops on new data later
        g["fill"] = next((b[m][1] for m in sorted(b) if ENTRY <= m <= ENTRY_LATEST), None)
        g["out"] = next((b[m][1] for m in sorted(b) if m >= EXIT), b[max(b)][4] if b else None)
    rec["nifty_minutes"] = {m: [c[1], c[4]] for m, c in sorted(candles(NIFTY).items())}
    rec["closed_at"] = str(now())
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(file)
    r = result(rec)
    print(f"{rec['date']} closed. " + (f"{r['trade']}: {r['net']:+.1f} points after costs at bid/ask prices, {r['model_net']:+.1f} by the backtest's method" if r else "No trade today"))


def result(rec):
    """Net points of a closed paper trade, at screen prices and by the backtest's method."""
    if not rec["trade"] or "closed_at" not in rec:
        return None
    legs, day, qty = {(g["side"], g["z"]): g for g in rec["legs"]}, dt.date.fromisoformat(rec["date"]), rec["lot"] * LOTS
    net = model = 0.0
    complete = True
    for sign, side, z in STRUCTURES[rec["trade"]]:
        g, px = legs[side, z], []
        for act, quote, bar in ((sign, g["entry_quote"], g["fill"]), (-sign, g["exit_quote"], g["out"])):
            lvl = (quote or {}).get("ask" if act > 0 else "bid")
            complete &= lvl is not None
            p = lvl["price"] if lvl else max(0.0, bar + act * 2 * max(bar * SLIPPAGE, TICK))
            px.append(p)
            net -= act * p + order_costs(day, "BUY" if act > 0 else "SELL", p, qty, BROKERAGE)["total"] / qty
        model += sign * (g["out"] - g["fill"]) - leg_cost(day, sign, g["fill"], g["out"], qty)
    return {"date": rec["date"], "trade": rec["trade"], "event": rec["event"] or "", "ev": rec["ev"][rec["trade"]]["ev"], "net": net, "max_loss": max_loss(rec), "model_net": model, "all_quotes": complete}


def verdict(x):
    """The plan, applied to the trades in order."""
    x = np.asarray(x, float)
    eq = np.r_[0, x.cumsum()]
    deep = np.flatnonzero(np.maximum.accumulate(eq) - eq > 1250)
    for n in range(1, len(x) + 1):
        if len(deep) and n >= deep[0]:
            return f"REJECT at trade {n}: drawdown above 1,250 points"
        if n in (60, 100, 150, 200) and x[:n].mean() + 1.2816 * x[:n].std(ddof=1) / n ** .5 < 5:
            return f"REJECT at trade {n}: an average of 5 points is out of reach"
        if n == 260:
            y = x[:n]
            ok = y.mean() >= 5 and y.mean() - 1.96 * y.std(ddof=1) / n ** .5 > 0 and np.sort(y)[:-5].sum() > 0
            return "ACCEPT: passed at 260 trades" if ok else "REJECT: did not pass at 260 trades"
    return f"UNDECIDED: {len(x)} of 260 trades"


def report():
    recs = [json.loads(f.read_text()) for f in sorted(PAPER.glob("*.json"))]
    waiting = [r["date"] for r in recs if r["trade"] and "closed_at" not in r]
    t = pd.DataFrame([r for r in map(result, recs) if r])
    print(f"{len(recs)} days recorded, {len(t)} closed paper trades, not closed: {waiting or 'none'}")
    if len(t):
        print(t.round(1).to_string(index=False))
        print(f"average {t.net.mean():+.1f} at screen prices, {t.model_net.mean():+.1f} by the backtest's method, {t.ev.mean():+.1f} expected")
    if waiting:
        print("No verdict until every trade is closed")
        return
    print("baseline: ", verdict(t.net if len(t) else []))
    print("no events:", verdict(t.net[t.event == ""] if len(t) else []))


if __name__ == "__main__":
    args = sys.argv[1:]
    step = {"open": open_day, "close": close_day, "report": report}.get(args[0] if args else "")
    if step is None or len(args) > (2 if step is open_day else 1):
        raise SystemExit(__doc__)
    if step is not report:
        up.MIN_INTERVAL = 0.1
        up.load_accounts()
    step(*map(float, args[1:]))
