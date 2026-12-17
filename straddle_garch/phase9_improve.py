"""Phase 9 - audit the frozen Phase 8 strategy (git tag baseline-v1) and test improvements one at a time.

PLAN, committed before any of these tests was run. All data here has been used before, so nothing below can prove an
edge; it can only decide what deserves a prospective test.

Scenario models (how today's outcomes are simulated). Judged on FORECAST accuracy over all days, not on profit:
  cond_vix, cond_gap, cond_expiry   z-scores only from earlier days in the same group (VIX third; |gap|/SD third;
                                    expiry day or not). At least 150 earlier days in the group, else unconditional.
                                    Score: CRPS of the z forecast, sessions from Jul 2023.
  joint_iv      NIFTY and IV move together: for each leg, the change in log IV is fitted on z and |z| from earlier option
                days of the same class (expiry day: at least 40 days, other: at least 60), plus resampled residuals.
                Fitting every strike separately carries the skew. Score: squared error of predicted gross profit.
  Keep if better than the baseline with p < 0.05 after Holm's correction for these 4 tests.

Decision rules, each changed alone. Judged on daily return on maximum loss (net / max loss, 0 if no trade):
  min_edge      EV must be positive with slippage doubled and the SD raised by its one-sided 90% estimation error
                (from the past 250 values of z squared)
  risk_adjusted choose by EV / expected shortfall (mean of the worst 5% of scenarios) instead of EV
  more_structures  add 5 fixed alternatives: narrow fly (wings at 1 SD), two lopsided flies, put spread, call spread
  expiry_only   trade on expiry day only
  Keep if the 95% block-bootstrap range of the daily difference from the baseline is above zero.

Sizing: risk 1% of capital per trade on maximum loss, against fixed 10 lots. Compared on drawdown relative to profit.

  python phase9_improve.py --audit | --diagnose | --models | --rules | --robust
"""
import json
import sys

import numpy as np
import pandas as pd

from phase1_get_data import DATA
from phase7_get_intraday import INTRADAY, option_file
from phase7_intraday import ENTRY, EXIT, LOTS, SLIPPAGE, TICK, day_share
from phase8_day_sd import features, sessions, walk_forward
from phase8_ev_strategy import black, choose, day_table, leg_iv
from costs import order_costs
from phase4_backtest import BROKERAGE

LEGS = (("PE", -2), ("PE", -1), ("PE", 0), ("CE", 0), ("CE", 1), ("CE", 2))
#              P-2 P-1 P0  C0  C1  C2
S = {"condor": (1, -1, 0, 0, -1, 1), "fly": (1, 0, -1, -1, 0, 1)}
MORE = {"narrow_fly": (0, 1, -1, -1, 1, 0), "fly_tight_put": (0, 1, -1, -1, 0, 1), "fly_tight_call": (1, 0, -1, -1, 1, 0),
        "put_spread": (1, -1, 0, 0, 0, 0), "call_spread": (0, 0, 0, 0, -1, 1)}
ALL = S | MORE
MIN_GROUP, PANEL = 150, DATA / "phase9_panel.pkl"
CAPITAL, RISK = 2_500_000, 0.01


# ------------------------------------------------------------------ data
def build_panel():
    """One record per session with every leg's prices, plus the z history. Cached on disk."""
    if PANEL.exists():
        return pd.read_pickle(PANEL)
    nifty = pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date")
    share = day_share(nifty)
    lots = {f.stem: json.loads(f.read_text())[0]["lot_size"] for f in (INTRADAY / "contracts").glob("*.json")}
    cache, rows = {}, []
    for r in day_table().to_dict("records"):
        d = pd.Timestamp(r["date"])
        left = nifty.index[nifty.index.get_loc(d):].searchsorted(pd.Timestamp(r["expiry"]), side="right")
        rec = dict(date=r["date"], expiry=r["expiry"], left=left, sd=r["sd"], lot=lots[r["expiry"]], spot=r["spot"],
                   t_in=(share * 370 / 375 + left - 1) / 252, t_out=(share * 15 / 375 + left - 1) / 252)
        cols = {k: [] for k in ("k", "seen", "fill", "out", "fill_hi", "fill_lo", "out_hi", "out_lo", "vol", "stale")}
        for side, z in LEGS:
            f = option_file(r["expiry"], r[f"k{z}"], side)
            if f not in cache:
                by = {}
                for c in sorted(json.loads(f.read_text())["candles"]) if f.exists() else []:
                    by.setdefault(c[0][:10], []).append((c[0][11:16], *c[1:6]))
                cache[f] = by
            b = {x[0]: x for x in cache[f].get(r["date"], [])}
            if not {"09:19", ENTRY, EXIT} <= b.keys():
                break
            i, o = b[ENTRY], b[EXIT]
            for k, v in zip(cols, (r[f"k{z}"], b["09:19"][4], i[1], o[1], i[2], i[3], o[2], o[3], min(i[5], o[5]), b["09:19"][5] == 0)):
                cols[k].append(v)
        if len(cols["k"]) == 6:
            rows.append(rec | {k: np.array(v, float) for k, v in cols.items()})
    p = pd.DataFrame(rows).set_index("date")
    p["f_in"] = [k[2] + s[3] - s[2] for k, s in zip(p.k, p.seen)]
    p["f_out"] = [k[2] + s[3] - s[2] for k, s in zip(p.k, p.out)]
    p["iv"] = [np.array([leg_iv(s, f, k, t, side) for s, k, (side, _) in zip(q, ks, LEGS)]) for q, ks, f, t in zip(p.seen, p.k, p.f_in, p.t_in)]
    p.to_pickle(PANEL)
    return p


def z_history():
    h = pd.read_csv(DATA / "day_sd.csv", index_col="date").dropna()
    h["z"] = h.move / h.sd
    n = pd.read_csv(DATA / "clean" / "nifty_daily.csv", index_col="date")
    v = pd.read_csv(DATA / "clean" / "india_vix_daily.csv", index_col="date").close
    h["vix"] = v.shift(1).reindex(h.index).ffill()
    h["gap"] = np.log(n.open / n.close.shift(1)).reindex(h.index).abs() / h.sd
    listed = set(json.loads((DATA / "raw" / "expiries.json").read_text()))
    first, days = min(listed), pd.DatetimeIndex(n.index)
    old = set()                                           # before Oct 2024: Thursday, or the session before it if closed
    for t in pd.date_range("2022-01-06", first, freq="W-THU", inclusive="left"):
        old.add(str(days[days <= t][-1].date()))
    h["expiry_day"] = [d in listed or d in old for d in h.index]
    return h


# ------------------------------------------------------------------ simulation
def groups(h, i, kind):
    """Positions of earlier days to use for day i (i is the position in h)."""
    past = np.arange(i)
    if kind == "base":
        return past
    if kind == "cond_expiry":
        same = h.expiry_day.to_numpy()[:i] == h.expiry_day.iloc[i]
    else:
        x = h["vix" if kind == "cond_vix" else "gap"].to_numpy()
        cut = np.quantile(x[:i], [1 / 3, 2 / 3])
        same = np.searchsorted(cut, x[:i]) == np.searchsorted(cut, x[i])
    return past[same] if same.sum() >= MIN_GROUP else past


def log_iv_change(p):
    """Change in log IV of each leg's strike from 09:19 to 15:15, using the out-of-the-money price at that strike."""
    out = np.full((len(p), 6), np.nan)
    for i, r in enumerate(p.itertuples()):
        for j, (side, _) in enumerate(LEGS):
            k, price = r.k[j], r.out[j]
            otm = "CE" if k >= r.f_out else "PE"
            if otm != side:
                price = price - (r.f_out - k) if side == "CE" else price - (k - r.f_out)
            v = leg_iv(max(price, TICK), r.f_out, k, r.t_out, otm)
            if v > 0 and r.iv[j] > 0:
                out[i, j] = np.clip(np.log(v / r.iv[j]), -1.5, 1.5)
    return out


def joint_shift(p, change, pos, z_past, rng):
    """Simulated log-IV changes (scenarios x legs) for session number pos, or None if there is too little history."""
    expiry = (p.left == 1).to_numpy()
    idx = np.flatnonzero((expiry[:pos] == expiry[pos]) & np.isfinite(change[:pos]).all(axis=1))
    if len(idx) < (40 if expiry[pos] else 60):
        return None
    z = p.z.to_numpy()[idx]
    X = np.column_stack([np.ones(len(z)), z, np.abs(z)])
    b = np.linalg.lstsq(X, change[idx], rcond=None)[0]
    res = change[idx] - X @ b
    zz = np.clip(z_past, -4, 4)
    return np.column_stack([np.ones(len(zz)), zz, np.abs(zz)]) @ b + res[rng.integers(0, len(res), len(zz))]


def simulate(r, z, shift=None, sd_up=1.0):
    """Change in each leg's price (scenarios x legs) and the average 15:15 price per leg."""
    f = r.f_in * np.exp(z * r.sd * sd_up)
    later = np.column_stack([black(f, r.k[j], r.t_out, r.iv[j] * (np.exp(shift[:, j]) if shift is not None else 1.0), side)
                             for j, (side, _) in enumerate(LEGS)])
    return later - r.seen, later.mean(axis=0)


def cost(r, w, p_in, p_out, slip=1.0):
    """Cost of opening and closing a structure, per unit, at 10 lots."""
    d, qty, c = pd.Timestamp(r.Index).date(), r.lot * LOTS, 0.0
    for s, a, b in zip(w, p_in, p_out):
        if s:
            x, y = ("BUY", "SELL") if s > 0 else ("SELL", "BUY")
            c += (order_costs(d, x, a, qty, BROKERAGE)["total"] + order_costs(d, y, b, qty, BROKERAGE)["total"]) / qty
            c += slip * (max(a * SLIPPAGE, TICK) + max(b * SLIPPAGE, TICK))
    return c


def max_loss(r, w, price):
    """Worst value at expiry over all strikes and far beyond them, per unit, before costs."""
    grid = np.r_[r.k, r.k[0] * 0.8, r.k[5] * 1.2]
    pay = sum(s * (np.maximum(grid - k, 0) if side == "CE" else np.maximum(k - grid, 0)) for s, k, (side, _) in zip(w, r.k, LEGS) if s)
    return -(pay - np.dot(w, price)).min()


def table(p, h, kind="base", structures=S, slip=1.0, sd_error=False):
    """What each structure was expected to do, and did, on every session."""
    zall, loc, rng = h.z.to_numpy(), {d: i for i, d in enumerate(h.index)}, np.random.default_rng(7)
    change = log_iv_change(p) if kind == "joint_iv" else None
    rows = []
    for pos, r in enumerate(p.itertuples()):
        i = loc[r.Index]
        z = zall[groups(h, i, "base" if kind == "joint_iv" else kind)]
        shift = joint_shift(p, change, pos, z, rng) if kind == "joint_iv" else None
        up = 1.0
        if sd_error:
            q = zall[max(0, i - 250):i] ** 2
            up = np.sqrt(1 + 1.2816 * q.std(ddof=1) / np.sqrt(len(q)))
        dp, later = simulate(r, z, shift, up)
        for name, w in structures.items():
            g = dp @ np.array(w, float)
            c = cost(r, w, r.seen, later, slip)
            net = np.sort(g - c)
            real = cost(r, w, r.fill, r.out)
            rows.append((r.Index, name, r.left, g.mean(), g.mean() - c, -net[:max(1, len(net) // 20)].mean(), (net > 0).mean(),
                         float(np.dot(w, r.out - r.seen)), float(np.dot(w, r.out - r.fill)), real, max_loss(r, w, r.fill),
                         shift is not None, r.lot))
    t = pd.DataFrame(rows, columns=["date", "structure", "left", "pred", "ev", "shortfall", "p_win", "seen_gross", "gross", "cost",
                                    "max_loss", "joint", "lot"])
    t["net"] = t.gross - t.cost
    t["r"] = t.net / t.max_loss
    return t


# ------------------------------------------------------------------ statistics
def hac_t(x, lags=10):
    """Mean, t-value (Newey-West) and variance inflation of a series."""
    x = np.asarray(x, float)
    u, n = x - x.mean(), len(x)
    v0 = (u ** 2).mean()
    v = v0 + 2 * sum((1 - k / (lags + 1)) * (u[k:] * u[:-k]).mean() for k in range(1, lags + 1) if k < n)
    return x.mean(), x.mean() / np.sqrt(v / n), v / v0


def block_ci(x, size=10, reps=5000, seed=1):
    x, g = np.asarray(x, float), np.random.default_rng(seed)
    n = len(x)
    start = g.integers(0, n, (reps, -(-n // size)))
    m = x[(start[:, :, None] + np.arange(size)) % n].reshape(reps, -1)[:, :n].mean(axis=1)
    return np.quantile(m, [0.025, 0.975])


def daily(t, days):
    return t.set_index("date").r.reindex(days).fillna(0.0)


def line(t, days):
    m, tv, _ = hac_t(t.net, 5) if len(t) > 10 else (t.net.mean(), np.nan, 1)
    eq = np.r_[0, t.net.cumsum()]
    late = t[t.date >= "2026-06"]
    s = t.net.sort_values()
    return {"trades": len(t), "net": t.net.sum(), "per_trade": m, "t": tv, "win_%": 100 * (t.net > 0).mean(), "avg_R_%": 100 * t.r.mean(),
            "worst5%_R_%": 100 * t.r.sort_values().iloc[:max(1, len(t) // 20)].mean(), "max_dd": (np.maximum.accumulate(eq) - eq).max(),
            "no_best5": s.iloc[:-5].sum(), "Jun-Dec26": late.net.sum()}


# ------------------------------------------------------------------ steps
def audit(p, h):
    base = pd.read_csv(DATA / "trades_ev.csv")
    t = table(p, h)
    mine = choose(t)
    j = base.merge(mine, on=["date", "structure"], how="outer", suffixes=("", "_2"), indicator=True)
    print("1 separate rebuild of the baseline:", j._merge.value_counts().to_dict(), "largest net difference", round((j.net - j.net_2).abs().max(), 4),
          "EV difference", round((j.ev - j.ev_2).abs().max(), 4))
    s, worst = sessions(), 0.0
    x0 = walk_forward(s, features(s))
    for d in list(p.index[::90]):
        c = s.loc[:d].copy()
        c.loc[d, ["rv_day", "rv_window", "move", "s_out", "s_in"]] = [9.0, 9.0, 0.5, 1.0, 1.0]       # corrupt the day itself
        worst = max(worst, abs(walk_forward(c, features(c)).loc[d] / x0.loc[d] - 1))
    print("2 look-ahead: change in SD forecast when the day's own outcome and all later days are removed or corrupted:", worst)
    st = np.array([a.any() for a in p.stale]); v = np.stack(p.vol.to_numpy())
    print(f"3 prices: days with a leg not traded in the 09:19 minute {st.sum()} of {len(p)}; smallest volume in entry/exit minute, 1st percentile (units): {np.quantile(v.min(axis=1), .01):.0f}")
    wd = pd.Series({e: pd.Timestamp(e).day_name() for e in p.expiry.unique()})
    print("4 expiry days before/after Sep 2025:", wd[wd.index < "2025-09-01"].value_counts().to_dict(), wd[wd.index >= "2025-09-01"].value_counts().to_dict())
    worst_fill = []
    for r in mine.itertuples():
        q, w = p.loc[r.date], np.array(S[r.structure])
        buy_in, sell_in = q.fill_hi, q.fill_lo
        ent, ex = np.where(w > 0, buy_in, sell_in), np.where(w > 0, q.out_lo, q.out_hi)
        worst_fill.append(float(np.dot(w, ex - ent)))
    print(f"5 fills: net {mine.net.sum():.0f}; if every leg got the worst price of its minute, both ways: {sum(worst_fill) - mine.cost.sum():.0f}; "
          f"moving from the 09:19 close to the 09:20 open cost {(mine.seen_gross - mine.gross).sum():.0f}")
    o = t[t.structure == "fly"]
    print("6 strikes rounded to 50: average wing distance in SD", round(float(np.mean([(r.k[5] - r.spot) / (r.spot * r.sd) for r in p.itertuples()])), 2),
          "| forward minus NIFTY, median points", round((p.f_in - p.spot).median(), 1), "| days with EV > 0:", len(mine), "| with 0 < EV < 2:", int(((mine.ev > 0) & (mine.ev < 2)).sum()))


def diagnose(p, h):
    t = table(p, h)
    m = choose(t)
    parts = []
    for r in t.itertuples():
        q, w = p.loc[r.date], np.array(S[r.structure], float)
        px = lambda f, tt: np.array([black(f, q.k[j], tt, q.iv[j], side) for j, (side, _) in enumerate(LEGS)])
        a, b = px(q.f_in, q.t_out), px(q.f_out, q.t_out)
        parts.append((w @ (a - q.seen), w @ (b - a), w @ (q.out - b), r.gross - r.seen_gross))
    t[["theta", "move", "iv_change", "fill"]] = parts
    t["period"] = np.where(t.date < "2026-06", "Oct24-May26", "Jun-Dec26")
    t = t.merge(m[["date", "structure"]].assign(traded=True), how="left", on=["date", "structure"])
    t["traded"] = t.traded.notna()
    cols = ["theta", "move", "iv_change", "fill", "cost", "net"]
    k = t[t.traded]
    print("Where the profit comes from, average points per trade (theta = time decay, move = loss from NIFTY moving)")
    print("traded\n", pd.concat([k.groupby("period")[cols].mean(), k[cols].mean().to_frame("all").T]).round(1).to_string())
    print("by expiry day\n", k.groupby(k.left == 1)[cols + ["ev"]].mean().round(1).assign(n=k.groupby(k.left == 1).size()).to_string())
    print("every fly, traded or not\n", t[t.structure == "fly"].groupby([t.left == 1, "traded"])[cols].mean().round(1).to_string())
    z = h.z.reindex(k.date).to_numpy(); z2 = pd.Series(z ** 2, index=k.index)
    imp = pd.Series([p.iv[d][2:4].mean() * np.sqrt(p.t_in[d] - p.t_out[d]) / p.sd[d] for d in k.date], index=k.index)
    vix = h.vix.reindex(k.date).to_numpy()
    print("traded days: mean z squared (1 = SD forecast right), implied / forecast SD, VIX\n", pd.DataFrame(
        {"z2": z2, "implied_over_forecast": imp, "vix": vix, "up": z > 0, "ev": k.ev, "p_win": k.p_win, "won": k.net > 0, "max_loss": k.max_loss}).groupby(k.period).mean().round(2).to_string())
    zz = h.loc["2024-10-01":]; print("all days, mean z squared by half-year:", (zz.z ** 2).groupby(zz.index.str[:4] + np.where(zz.index.str[5:7].astype(int) > 6, "H2", "H1")).mean().round(2).to_dict())
    a, b = k[k.period == "Oct24-May26"].net, k[k.period == "Jun-Dec26"].net
    g = np.random.default_rng(2); pool = k.net.to_numpy(); perm = np.array([(lambda s: s[:len(b)].mean() - s[len(b):].mean())(g.permutation(pool)) for _ in range(20000)])
    print(f"drop of {a.mean() - b.mean():.0f} points per trade: chance of a fall this large if nothing changed: {(perm <= b.mean() - a.mean()).mean():.2f}")
    s = np.sort(pool); sim = np.sort(g.choice(g.normal(pool.mean(), pool.std(ddof=1), 200000), (20000, len(pool))), axis=1)
    print(f"best 5 trades = {s[-5:].sum():.0f} of {pool.sum():.0f}; worst 5 = {s[:5].sum():.0f}; without both {s[5:-5].sum():.0f}; a normal sample with the same mean and spread has a median best-5 of {np.median(sim[:, -5:].sum(axis=1)):.0f}")
    lo = pd.qcut(h.vix.reindex(k.date).to_numpy(), 3, labels=["low VIX", "mid", "high VIX"]); print("by VIX third:", k.groupby(np.asarray(lo)).net.agg(["size", "mean"]).round(1).T.to_dict())


def crps(sample, y):
    x = np.sort(sample); n = len(x)
    return np.abs(x - y).mean() - ((2 * np.arange(1, n + 1) - n - 1) * x).sum() / n ** 2


def models(p, h):
    from scipy.stats import norm
    res = {}
    start = h.index.searchsorted("2023-07-01")
    c = {k: np.array([crps(h.z.to_numpy()[groups(h, i, k)], h.z.iloc[i]) for i in range(start, len(h))]) for k in ("base", "cond_vix", "cond_gap", "cond_expiry")}
    for k in ("cond_vix", "cond_gap", "cond_expiry"):
        m, tv, _ = hac_t(c["base"] - c[k])
        res[k] = (len(c[k]), c["base"].mean(), c[k].mean(), tv)
    b, j = table(p, h), table(p, h, "joint_iv")
    ok = j.joint.to_numpy()
    e0, e1 = ((b.pred - b.seen_gross) ** 2)[ok], ((j.pred - j.seen_gross) ** 2)[ok]
    d = (e0 - e1).groupby(b.date[ok]).mean()
    res["joint_iv"] = (len(d), e0.mean(), e1.mean(), hac_t(d)[1])
    r = pd.DataFrame(res, index=["days", "baseline_error", "new_error", "t"]).T
    r["p"] = 1 - norm.cdf(r.t)
    o = r.p.sort_values(); r["p_holm"] = np.minimum(1, np.maximum.accumulate(o * np.arange(len(o), 0, -1))).reindex(r.index)
    r["keep"] = r.p_holm < 0.05
    print(r.round(4).to_string())
    for lab, q in (("expiry day", ok & (b.left == 1)), ("other days", ok & (b.left > 1))):
        print(lab, "average gross profit: predicted by baseline %.1f, by joint IV %.1f, actual %.1f" % (b.pred[q].mean(), j.pred[q].mean(), b.seen_gross[q].mean()))
    days = p.index
    print("\nfor information only, trading results with each model\n", pd.DataFrame({k: line(choose(table(p, h, k)), days) for k in ("base", "cond_vix", "cond_gap", "cond_expiry", "joint_iv")}).round(1).to_string())


def rules(p, h):
    days = p.index
    b = table(p, h); base = choose(b)
    b["ratio"] = b.ev / b.shortfall.clip(lower=1)
    strict = table(p, h, slip=2.0, sd_error=True)
    wide = table(p, h, structures=ALL)
    keep = {"baseline": base, "min_edge": choose(strict), "risk_adjusted": choose(b, "ratio"), "more_structures": choose(wide), "expiry_only": base[base.left == 1]}
    print(pd.DataFrame({k: line(v, days) for k, v in keep.items()}).round(1).to_string())
    for k, v in list(keep.items())[1:]:
        d = daily(v, days) - daily(base, days); lo, hi = block_ci(d)
        print(f"{k:16s} change in daily return on max loss {100 * d.mean():+.3f}%  (95% {100 * lo:+.3f} to {100 * hi:+.3f})  {'KEEP' if lo > 0 else 'not supported'}")
    print("\neach structure alone, EV > 0\n", pd.DataFrame({k: line(wide[(wide.structure == k) & (wide.ev > 0)], days) for k in ALL if ((wide.structure == k) & (wide.ev > 0)).sum() > 1}).round(1).to_string())
    print("\nexpiry day vs other days\n", pd.DataFrame({k: line(v, days) for k, v in (("expiry day", base[base.left == 1]), ("other", base[base.left > 1]))}).round(1).to_string())
    lots = np.floor(CAPITAL * RISK / (base.max_loss * base.lot)); out = {}
    for k, n in (("fixed 10 lots", pd.Series(10.0, base.index)), ("1% risk", lots)):
        rs = base.net * base.lot * n; eq = np.r_[0, rs.cumsum()]; dd = (np.maximum.accumulate(eq) - eq).max()
        out[k] = {"avg_lots": n.mean(), "net_Rs": rs.sum(), "max_dd_Rs": dd, "worst_trade_Rs": rs.min(), "profit/drawdown": rs.sum() / dd, "t": rs.mean() / rs.std() * len(rs) ** .5, "dd_%_of_25_lakh": 100 * dd / CAPITAL}
    print("\nsizing (cost per unit as at 10 lots)\n", pd.DataFrame(out).round(2).to_string())


def robust(p, h):
    b = table(p, h); m = choose(b); n = m.net.to_numpy()
    print("block bootstrap of trades, 95% range per trade:", {k: np.round(block_ci(n, k), 1).tolist() for k in (1, 5, 10)})
    s = np.sort(n); print("net without best 1/3/5:", [round(s[:-k].sum()) for k in (1, 3, 5)], "| trimmed mean, 10% each side:", round(s[6:-6].mean(), 1), "| median trade", round(np.median(n), 1))
    print("net with costs x1.5 / x2 / x3 (same trades):", [round((m.gross - k * m.cost).sum()) for k in (1.5, 2, 3)])
    adverse = []
    for r in m.itertuples():
        q, w = p.loc[r.date], np.array(S[r.structure], float); lo = np.inf
        for z in (-4, -3, 3, 4):
            for up in (1.0, 1.5):
                f = q.f_in * np.exp(z * q.sd); lo = min(lo, w @ (np.array([black(f, q.k[j], q.t_out, q.iv[j] * up, side) for j, (side, _) in enumerate(LEGS)]) - q.fill))
        adverse.append(lo - r.cost)
    print(f"stress (NIFTY 3 to 4 SD either way, IV unchanged or +50%): average loss {np.mean(adverse):.0f}, worst {np.min(adverse):.0f} points; average maximum loss {m.max_loss.mean():.0f}")
    mean, tv, vif = hac_t(n, 5); sd, vif = n.std(ddof=1), max(1.0, vif)
    g = np.random.default_rng(4); trials = 40
    print(f"t-value {tv:.2f}; the best of {trials} worthless strategies would show about {np.median(g.standard_normal((20000, trials)).max(axis=1)):.2f}")
    for target in (5, 7.5, 10, 13.6):
        k = ((1.6449 + 0.8416) * sd / target) ** 2 * vif
        print(f"true edge {target} points a trade: {k:.0f} new trades for 80% power at one-sided 5%  (about {k / (len(m) / len(p) * 250):.0f} years)")


if __name__ == "__main__":
    steps = {"--audit": audit, "--diagnose": diagnose, "--models": models, "--rules": rules, "--robust": robust}
    if len(sys.argv) != 2 or sys.argv[1] not in steps:
        raise SystemExit(__doc__)
    panel, hist = build_panel(), z_history()
    panel["z"] = hist.z.reindex(panel.index)
    steps[sys.argv[1]](panel, hist)
