"""Phase 8, step 2 - intraday option selling by z-score, probability and expected value. Loss is always capped.

Rules, fixed before any result was seen:
  SD          forecast standard deviation of NIFTY's 09:20 to 15:15 move, from phase8_day_sd.py
  Strikes     nearest weekly expiry. Short legs at z = -1 and +1 (condor) or z = 0 (fly); bought legs at z = -2 and +2
  Probability every earlier day's z-score (move / forecast SD) since late 2022: the real distribution, fat tails included
  EV          for each of those z-scores, move NIFTY, reprice every leg for 15:15 at its own unchanged implied
              volatility (Black-76), and take the profit. EV = average over all z-scores, minus all costs
  Trade       at 09:19, the structure with the higher EV, only if that EV is above zero. Filled at the 09:20 open,
              closed at the 15:15 open, no stops: the bought legs cap the loss
  Size        10 lots. Costs: brokerage, taxes, fees, and slippage of 0.5% of premium (at least 0.05) on all 8 orders
  Period      1 Oct 2024 to 15 Dec 2026. All of it has been used by earlier phases, so this is a DEVELOPMENT result.
              Only trading on new data can confirm it.

  python phase8_ev_strategy.py --download    option data for the z = 1 and z = 2 strikes (needs the token file)
  python phase8_ev_strategy.py
Writes data/trades_ev.csv
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

import phase1_get_data as up
from costs import order_costs
from phase1_get_data import DATA, NIFTY, STRIKE_STEP, q
from phase4_backtest import BROKERAGE
from phase7_get_intraday import INTRADAY, option_file, plan
from phase7_intraday import ENTRY, ENTRY_LATEST, EXIT, LOTS, SLIPPAGE, TICK, contract_days, day_share

STRUCTURES = {"condor": ((1, "PE", -2), (-1, "PE", -1), (-1, "CE", 1), (1, "CE", 2)),
              "fly": ((1, "PE", -2), (-1, "PE", 0), (-1, "CE", 0), (1, "CE", 2))}      # (+1 buy / -1 sell, type, z)


def day_table():
    """Sessions of both periods with the SD forecast and the strike at each z."""
    p = pd.concat([plan("development")[0], plan("final")[0]], ignore_index=True)
    s = pd.read_csv(DATA / "day_sd.csv", index_col="date")
    p = p.join(s[["spot", "sd"]], on="date")
    if p.sd.isna().any():
        raise SystemExit(f"no SD forecast for {p.date[p.sd.isna()].tolist()[:5]}")
    for z in (-2, -1, 0, 1, 2):
        p[f"k{z}"] = ((p.spot * (1 + z * p.sd) / STRIKE_STEP + 0.5) // 1 * STRIKE_STEP).astype(int)
    p["k-1"], p["k1"] = np.minimum(p["k-1"], p.k0 - STRIKE_STEP), np.maximum(p["k1"], p.k0 + STRIKE_STEP)
    p["k-2"], p["k2"] = np.minimum(p["k-2"], p["k-1"] - STRIKE_STEP), np.maximum(p["k2"], p["k1"] + STRIKE_STEP)
    return p


def download():
    up.MIN_INTERVAL, up.WORKERS_PER_TOKEN = 0.15, 8
    up.load_accounts()
    p, need = day_table(), {}
    for z, side in ((-2, "PE"), (-1, "PE"), (1, "CE"), (2, "CE")):
        for r in p[["date", "expiry", f"k{z}"]].itertuples(index=False):
            key = (r[1], r[2], side)
            need[key] = min(need.get(key, r[0]), r[0])
    con = {e: {(int(c["strike_price"]), c["instrument_type"]): c["instrument_key"]
               for c in json.loads((INTRADAY / "contracts" / f"{e}.json").read_text())} for e in p.expiry.unique()}
    jobs, unlisted = [], []
    for (e, k, side), start in need.items():
        f = option_file(e, k, side)
        have = f.exists() and any(c[0][:10] <= start for c in json.loads(f.read_text())["candles"][-1:])
        if have:
            continue
        key = con[e].get((k, side))
        if key is None:
            unlisted.append(f"{e} {k}{side}")
            continue
        f.unlink(missing_ok=True)                       # saved earlier for a later start date: fetch the longer history
        jobs.append((f, f"/v2/expired-instruments/historical-candle/{q(key)}/1minute/{e}/{start}"))
    print(f"{len(jobs)} option files to download; not listed: {unlisted or 'none'}", flush=True)
    up.run_all(jobs)
    print(f"done; requests per account: {[a.n for a in up.ACCOUNTS]}")


def black(f, k, t, v, side):
    """Undiscounted Black-76 price; f may be an array."""
    sd = np.maximum(v * np.sqrt(t), 1e-9)
    d1 = np.log(f / k) / sd + sd / 2
    call = f * norm.cdf(d1) - k * norm.cdf(d1 - sd)
    return call if side == "CE" else call - f + k


def leg_iv(price, f, k, t, side):
    """Implied volatility, or 0 if the price is at or below what the option is worth with no volatility."""
    g = lambda v: black(f, k, t, v, side) - price
    return 0.0 if g(1e-4) >= 0 else brentq(g, 1e-4, 10)


def leg_cost(d, sign, price_in, price_out, qty):
    """Slippage, brokerage, taxes and fees of opening and closing one leg, per unit."""
    first, last = ("BUY", "SELL") if sign > 0 else ("SELL", "BUY")
    fees = order_costs(d, first, price_in, qty, BROKERAGE)["total"] + order_costs(d, last, price_out, qty, BROKERAGE)["total"]
    return max(price_in * SLIPPAGE, TICK) + max(price_out * SLIPPAGE, TICK) + fees / qty


def evaluate():
    """One row per session and structure: what was expected at 09:19 and what happened."""
    p = day_table()
    hist = pd.read_csv(DATA / "day_sd.csv", index_col="date").dropna()
    z_all, z_dates = (hist.move / hist.sd).to_numpy(), hist.index.to_numpy()
    nifty = pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date")
    share, lots = day_share(nifty), {f.stem: json.loads(f.read_text())[0]["lot_size"] for f in (INTRADAY / "contracts").glob("*.json")}
    grid = norm.ppf((np.arange(1000) + 0.5) / 1000)
    rows, skipped = [], []
    for r in p.to_dict("records"):
        d, left = pd.Timestamp(r["date"]), None
        left = nifty.index[nifty.index.get_loc(d):].searchsorted(pd.Timestamp(r["expiry"]), side="right")
        t_in, t_out = (share * 370 / 375 + left - 1) / 252, (share * 15 / 375 + left - 1) / 252
        legs = {}
        for side, z in (("PE", -2), ("PE", -1), ("PE", 0), ("CE", 0), ("CE", 1), ("CE", 2)):
            f = option_file(r["expiry"], r[f"k{z}"], side)
            b = contract_days(r["expiry"], r[f"k{z}"], side).get(r["date"], []) if f.exists() else []
            seen = [x[4] for x in b if x[0] < ENTRY]
            fill = next((x[1] for x in b if ENTRY <= x[0] <= ENTRY_LATEST), None)
            out = next((x[1] for x in b if x[0] >= EXIT), b[-1][4] if b else None)
            if not seen or fill is None:
                break
            legs[side, z] = (seen[-1], fill, out)
        if len(legs) < 6:
            skipped.append(r["date"])
            continue
        fwd = r["k0"] + legs["CE", 0][0] - legs["PE", 0][0]
        past = z_all[z_dates < r["date"]]
        qty = lots[r["expiry"]] * LOTS
        for name, parts in STRUCTURES.items():
            pnl_e, pnl_n, cost_e, gross, cost = np.zeros(len(past)), np.zeros(len(grid)), 0.0, 0.0, 0.0
            for sign, side, z in parts:
                seen, fill, out = legs[side, z]
                k = r[f"k{z}"]
                v = leg_iv(seen, fwd, k, t_in, side)
                later = black(fwd * np.exp(past * r["sd"]), k, t_out, v, side)
                pnl_e += sign * (later - seen)
                pnl_n += sign * (black(fwd * np.exp(grid * r["sd"]), k, t_out, v, side) - seen)
                cost_e += leg_cost(d.date(), sign, seen, later.mean(), qty)
                gross += sign * (out - fill)
                cost += leg_cost(d.date(), sign, fill, out, qty)
            credit = -sum(s * legs[side, z][1] for s, side, z in parts)
            width = max(r["k2"] - r[f"k{parts[2][2]}"], r[f"k{parts[1][2]}"] - r["k-2"])
            rows.append(dict(date=r["date"], expiry=r["expiry"], sessions_left=left, structure=name, sd=r["sd"], lot=lots[r["expiry"]],
                             credit=credit, max_loss=width - credit, ev=pnl_e.mean() - cost_e, ev_normal=pnl_n.mean() - cost_e,
                             p_win=(pnl_e > cost_e).mean(), gross=gross, cost=cost, net=gross - cost))
    return pd.DataFrame(rows), skipped


def choose(e, col="ev"):
    """The structure with the higher EV each day, only if above zero."""
    b = e.loc[e.groupby("date")[col].idxmax()]
    return b[b[col] > 0]


def summary(t, sessions):
    net = t.net.to_numpy()
    daily = np.r_[net, np.zeros(sessions - len(t))]
    eq = np.r_[0, net.cumsum()]
    win, loss = net[net > 0], net[net <= 0]
    boot = np.random.default_rng(0).choice(net, (10000, len(net))).mean(axis=1)
    return {"trades": len(t), "gross_pts": t.gross.sum(), "cost_pts": t.cost.sum(), "net_pts": net.sum(), "actual_EV": net.mean(),
            "ci95_low": np.quantile(boot, .025), "ci95_high": np.quantile(boot, .975), "expected_EV": t.ev.mean(),
            "win_%": 100 * len(win) / len(net), "expected_win_%": 100 * t.p_win.mean(), "avg_win": win.mean(), "avg_loss": loss.mean(),
            "breakeven_win_%": 100 * -loss.mean() / (win.mean() - loss.mean()), "profit_factor": win.sum() / -loss.sum(),
            "edge_per_risk_%": 100 * (t.net / t.max_loss).mean(), "sharpe": daily.mean() / daily.std(ddof=1) * 252 ** .5,
            "max_drawdown": (np.maximum.accumulate(eq) - eq).max(), "worst": net.min(),
            "trades_for_proof": (1.96 * net.std(ddof=1) / net.mean()) ** 2 if net.mean() > 0 else np.nan}


def main():
    if "--download" in sys.argv[1:]:
        return download()
    e, skipped = evaluate()
    e.round(4).to_csv(DATA / "ev_all_days.csv", index=False, lineterminator="\n")
    main_trades = choose(e)
    main_trades.round(4).to_csv(DATA / "trades_ev.csv", index=False, lineterminator="\n")
    sets = {"MAIN best EV>0": main_trades, "EV>0, normal curve": choose(e, "ev_normal"),
            "condor every day": e[e.structure == "condor"], "fly every day": e[e.structure == "fly"]}
    n = e.date.nunique()
    print(f"{n} sessions {e.date.min()} -> {e.date.max()}; skipped {len(skipped)} {skipped[:6]}; main picks {main_trades.structure.value_counts().to_dict()}")
    print(pd.DataFrame({k: summary(t, n) for k, t in sets.items() if len(t) > 1}).round(2).to_string())
    for label, a, b in (("Oct 2024 to May 2026", "2024", "2026-06"), ("Jun to Dec 2026", "2026-06", "2027")):
        t = main_trades[(main_trades.date >= a) & (main_trades.date < b)]
        print(f"main, {label}: {len(t)} trades, net {t.net.sum():.0f}, per trade {t.net.mean():.1f}")


if __name__ == "__main__":
    main()
