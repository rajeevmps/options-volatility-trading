"""Phase 12 - risk management and position sizing for the frozen Phase 8 strategy.

PLAN, committed before any of this was run. Risk rules can limit losses; they cannot create an edge. All data has been
used before. R = net profit / maximum loss of the trade.

A. Exit and hedge rules, on 1-minute prices. Checked at each minute's close, filled at the next minute's open with exit
   slippage doubled.
   stop         close everything once the loss reaches 50% of the maximum loss
   trail        once profit has reached 25% of the credit, close when half of the best profit is given back
   stop+trail   both
   hedge        NIFTY futures: every 5 minutes, if net delta is beyond 0.20, bring it back to about zero in whole lots
   Sample       all sessions, the structure with the higher EV each day, traded or not (about 538), because 64 trades are
                too few to judge a stop. Then the 64 real trades.
   Keep if      the average of the worst 5% of R improves reliably over all sessions (98.75% block-bootstrap range above
                zero: 4 tests), AND average R is not lower over all sessions, AND not lower on the 64 trades.

B. Daily risk check: half size when the SD forecast has been too low lately (mean z squared of the last 20 sessions > 1.5).
   Keep if      average R over all sessions is lower on flagged days, p < 0.05.

C. Position size, as a share of capital lost if a trade hits its maximum loss: 0.25, 0.5, 1, 1.5, 2 or 3%.
   Choose       the largest size whose drawdown over 260 trades stays below 20% of capital in 95% of simulations IF THE
                TRUE EDGE IS ZERO. The edge is unproven, so size must survive it not existing.

D. Drawdown control: half size while capital is 5% below its peak, quarter size while 10% below.
   Keep if      average profit / 95% drawdown is at least 10% better than constant size.

  python phase12_risk.py
"""
import numpy as np
import pandas as pd

from costs import order_costs
from phase1_get_data import DATA
from phase4_backtest import BROKERAGE
from phase5_hedged import FUT_SLIPPAGE
from phase7_get_intraday import INTRADAY
from phase7_intraday import LOTS, SLIPPAGE, TICK, contract_days
from phase8_ev_strategy import choose
from phase9_improve import LEGS, S, build_panel, cost, hac_t, table, z_history
from scipy.stats import norm
import json

STOP, TRAIL_FROM, TRAIL_GIVE, BAND = 0.50, 0.25, 0.50, 0.20
SIZES, PATHS = (0.0025, 0.005, 0.01, 0.015, 0.02, 0.03), DATA / "phase12_paths.pkl"
MIN = [f"{m // 60:02d}:{m % 60:02d}" for m in range(9 * 60 + 20, 15 * 60 + 16)]          # 09:20 ... 15:15


def minute_paths(p):
    """{date: (opens, closes, nifty opens)}; minutes x legs. Cached on disk."""
    if PATHS.exists():
        return pd.read_pickle(PATHS)
    spot = {}
    for f in (INTRADAY / "nifty").glob("*.json"):
        if f.stem >= "2024-10":
            for c in json.loads(f.read_text())["candles"]:
                spot.setdefault(c[0][:10], {})[c[0][11:16]] = c[1]
    out = {}
    for r in p.itertuples():
        bars = [{b[0]: b for b in contract_days(r.expiry, int(r.k[j]), side)[r.Index]} for j, (side, _) in enumerate(LEGS)]
        o = pd.DataFrame([[b[m][1] if m in b else np.nan for b in bars] for m in MIN])
        c = pd.DataFrame([[b[m][4] if m in b else np.nan for b in bars] for m in MIN]).ffill()
        out[r.Index] = (o.fillna(c.shift(1)).to_numpy(), c.to_numpy(), pd.Series(spot[r.Index]).reindex(MIN).ffill().to_numpy())
    pd.to_pickle(out, PATHS)
    return out


def exit_minute(profit, credit, max_loss, stop, trail):
    """Index of the minute whose open is the exit. profit: at each minute's close from 09:20."""
    hit = np.zeros(len(profit), bool)
    if stop:
        hit |= profit <= -STOP * max_loss
    if trail:
        best = np.maximum.accumulate(profit)
        hit |= (best >= TRAIL_FROM * credit) & (profit <= best * (1 - TRAIL_GIVE))
    at = np.flatnonzero(hit[:-1])
    return (at[0] + 1, True) if len(at) else (len(profit) - 1, False)


def leg_delta(f, k, t, v, side):
    d = norm.cdf(np.log(f / k) / np.maximum(v * np.sqrt(t), 1e-9) + v * np.sqrt(t) / 2)
    return d if side == "CE" else d - 1


def hedge_result(r, w, nifty):
    """Profit minus cost of the futures hedge, per unit."""
    day, qty, held, pnl, c = pd.Timestamp(r.Index).date(), r.lot, 0, 0.0, 0.0
    last = len(MIN) - 1
    t = np.linspace(r.t_in, r.t_out, len(MIN))
    fwd = r.f_in * nifty / r.spot
    prev = nifty[0]
    for m in range(0, last + 1, 5):
        pnl += held / LOTS * (nifty[m] - prev)
        prev = nifty[m]
        if m == last:
            new = 0
        else:
            net = sum(s * leg_delta(fwd[m], r.k[j], t[m], r.iv[j], side) for j, (s, (side, _)) in enumerate(zip(w, LEGS)) if s)
            new = int(-np.rint(net * LOTS)) if abs(net + held / LOTS) > BAND else held
        n = new - held
        if n:
            q = abs(n) * qty
            c += (order_costs(day, "BUY" if n > 0 else "SELL", nifty[m], q, BROKERAGE, "futures")["total"] + FUT_SLIPPAGE * nifty[m] * q) / (qty * LOTS)
        held = new
    return pnl - c


def apply_rules(p, trades, paths):
    """R of every trade under every rule."""
    rows = []
    for t in trades.itertuples():
        w = np.array(S[t.structure], float)
        r = next(p.loc[[t.date]].itertuples())
        o, c, nifty = paths[t.date]
        profit, credit = c @ w - w @ r.fill, -(w @ r.fill)
        rec = {"date": t.date, "max_loss": t.max_loss, "baseline": t.net}
        for name, s, tr in (("stop", True, False), ("trail", False, True), ("stop+trail", True, True)):
            m, early = exit_minute(profit, credit, t.max_loss, s, tr)
            px = o[m] if early else r.out
            k = cost(r, w, r.fill, px)
            if early:
                k += sum(max(x * SLIPPAGE, TICK) for x, s_ in zip(px, w) if s_)
            rec[name], rec[name + "_early"] = w @ (px - r.fill) - k, early
        rec["hedge"] = t.net + hedge_result(r, w, nifty)
        rows.append(rec)
    d = pd.DataFrame(rows).set_index("date")
    names = ["baseline", "stop", "trail", "stop+trail", "hedge"]
    return d, d[names].div(d.max_loss, axis=0)


def worst(x, share=0.05):
    x = np.sort(x, axis=-1)
    return x[..., :max(1, int(x.shape[-1] * share))].mean(axis=-1)


def blocks(n, size, length, reps, seed):
    g = np.random.default_rng(seed)
    start = g.integers(0, n, (reps, -(-length // size)))
    return ((start[:, :, None] + np.arange(size)) % n).reshape(reps, -1)[:, :length]


def equity(r, size, control=False):
    """Simulated capital paths (simulations x trades), compounding. Returns final profit and largest drawdown, share of capital."""
    cap, peak, dd = np.ones(len(r)), np.ones(len(r)), np.zeros(len(r))
    for j in range(r.shape[1]):
        now = 1 - cap / peak
        k = np.where(now >= 0.10, 0.25, np.where(now >= 0.05, 0.5, 1.0)) if control else 1.0
        cap = cap * (1 + size * k * r[:, j])
        peak = np.maximum(peak, cap)
        dd = np.maximum(dd, 1 - cap / peak)
    return cap - 1, dd


def main():
    p, h = build_panel(), z_history()
    p["z"] = h.z.reindex(p.index)
    t = table(p, h)
    every = t.loc[t.groupby("date").ev.idxmax()]
    real = choose(t)
    paths = minute_paths(p)
    pts, R = apply_rules(p, every, paths)
    mine = R.loc[real.date]
    print(f"A. exit and hedge rules: {len(R)} sessions, {len(mine)} real trades")
    idx = blocks(len(R), 5, len(R), 4000, 1)
    rows = {}
    for c in R:
        x, y = R[c].to_numpy(), mine[c].to_numpy()
        m = pts.loc[real.date, c]
        eq = np.r_[0, m.cumsum()]
        rows[c] = {"all_avg_R%": 100 * x.mean(), "all_worst5%": 100 * worst(x), "early_exit%": 100 * pts[c + "_early"].mean() if c + "_early" in pts else np.nan,
                   "64_net_pts": m.sum(), "64_avg_R%": 100 * y.mean(), "64_worst5%": 100 * worst(y), "64_win%": 100 * (y > 0).mean(),
                   "64_max_dd": (np.maximum.accumulate(eq) - eq).max(), "64_no_best5": m.sort_values().iloc[:-5].sum(), "Jun-Dec26": m[m.index >= "2026-06"].sum()}
    print(pd.DataFrame(rows).round(1).to_string())
    b = R.baseline.to_numpy()
    for c in R.columns[1:]:
        x = R[c].to_numpy()
        lo, hi = np.quantile(worst(x[idx]) - worst(b[idx]), [0.00625, 0.99375])
        ml, mh = np.quantile((x - b)[idx].mean(axis=1), [0.025, 0.975])
        ok = lo > 0 and x.mean() >= b.mean() and mine[c].mean() >= mine.baseline.mean()
        print(f"  {c:11s} worst 5% changes by {100 * (worst(x) - worst(b)):+.1f}% (98.75%: {100 * lo:+.1f} to {100 * hi:+.1f}); average R by "
              f"{100 * (x.mean() - b.mean()):+.2f}% (95%: {100 * ml:+.2f} to {100 * mh:+.2f})  {'KEEP' if ok else 'not kept'}")

    print("\nB. daily risk check")
    flag = ((h.z ** 2).rolling(20).mean().shift(1) > 1.5).reindex(R.index)
    a, o = b[flag], b[~flag]
    g = np.random.default_rng(2)
    perm = np.array([(lambda q: q[:len(a)].mean() - q[len(a):].mean())(g.permutation(b)) for _ in range(10000)])
    pv = (perm <= a.mean() - o.mean()).mean()
    f2 = flag.loc[mine.index]
    print(f"  flagged {len(a)} of {len(b)} sessions: average R {100 * a.mean():+.1f}% against {100 * o.mean():+.1f}%, p = {pv:.3f}  {'KEEP' if pv < 0.05 else 'not kept'}"
          f"; of the 64 trades {f2.sum()} flagged, average R {100 * mine.baseline[f2].mean():+.1f}% against {100 * mine.baseline[~f2].mean():+.1f}%")

    r = mine.baseline.to_numpy()
    sims = blocks(len(r), 5, 260, 10000, 3)
    edge, zero = r[sims], (r - r.mean())[sims]
    print(f"\nC. position size, 260 trades. Backtest average R {100 * r.mean():.1f}%, spread {100 * r.std(ddof=1):.0f}%, t = {hac_t(r, 5)[1]:.1f}")
    out, pick = {}, None
    for s in SIZES:
        (pe, de), (pz, dz) = equity(edge, s), equity(zero, s)
        out[f"{100 * s:g}%"] = {"zero edge: 95% drawdown": 100 * np.quantile(dz, .95), "zero edge: chance of 20% dd": 100 * (dz > .2).mean(), "zero edge: chance of loss": 100 * (pz < 0).mean(),
                                "backtest edge: median profit": 100 * np.median(pe), "backtest edge: 95% drawdown": 100 * np.quantile(de, .95)}
        pick = s if np.quantile(dz, .95) < 0.20 else pick
    print(pd.DataFrame(out).round(1).to_string())
    print(f"  chosen size: {f'{100 * pick:g}% of capital' if pick else 'none passes'}")
    need = real.max_loss * real.lot
    print(f"  capital needed for 1 lot at the chosen size: median Rs {need.median() / (pick or .01):,.0f}, 90% of trades Rs {need.quantile(.9) / (pick or .01):,.0f}")

    print("\nD. drawdown control")
    for s in sorted({pick or 0.01, 0.01, 0.02}):
        (p0, d0), (p1, d1) = equity(edge, s), equity(edge, s, True)
        q0, q1 = p0.mean() / np.quantile(d0, .95), p1.mean() / np.quantile(d1, .95)
        z0, z1 = equity(zero, s)[1], equity(zero, s, True)[1]
        print(f"  size {100 * s:g}%: profit {100 * p0.mean():.1f}% -> {100 * p1.mean():.1f}%, 95% drawdown {100 * np.quantile(d0, .95):.1f}% -> {100 * np.quantile(d1, .95):.1f}%, "
              f"ratio {q0:.2f} -> {q1:.2f} ({100 * (q1 / q0 - 1):+.0f}%)  {'KEEP' if q1 / q0 >= 1.1 else 'not kept'}; if no edge, 95% drawdown {100 * np.quantile(z0, .95):.1f}% -> {100 * np.quantile(z1, .95):.1f}%")


if __name__ == "__main__":
    main()
