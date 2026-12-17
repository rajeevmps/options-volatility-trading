"""Phase 11 - two ideas tested against the frozen Phase 8 baseline: expiry-day volatility, and no trades on event days.

PLAN, committed before any of this was run. All data has been used before, so a pass only earns a new paper test.

A. Expiry-day volatility. The SD forecast of the 09:20 to 15:15 move on expiry days. Other days keep the baseline.
   expiry_history   the same regression, but yesterday's / 5-day / 22-day variance are replaced by the variance of the
                    last expiry day / last 4 / last 12 expiry days (09:20 to 15:15), fitted only on earlier expiry days
                    (at least 40)
   expiry_level     the baseline regression on all days plus one extra term: expiry day or not
   Test   QLIKE error on every expiry day from Jul 2023 to 15 Dec 2026. Keep if better than the baseline with p < 0.05
          after Holm's correction for the 2 tests.
   Then   trading results with the new SD in the probabilities and EV. Strikes stay where the baseline put them,
          because only those options were downloaded.

B. Event days. Dates known in advance, in event_days.csv: RBI policy announcement, Union Budget, general election result
   and the first session after its exit polls, and the first Indian session after a US Fed decision.
   Question 1   are moves larger than forecast on event days? z squared, event days against the rest
   Question 2   does removing them improve the baseline's daily return on maximum loss? (95% block-bootstrap range)
   Avoiding event days is the user's risk rule, so it can be adopted without passing; the numbers show what it costs or
   gains.

  python phase11_expiry_events.py
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from phase1_get_data import HERE
from phase8_day_sd import EPS, features, qlike, sessions, walk_forward
from phase8_ev_strategy import choose
from phase9_improve import block_ci, build_panel, daily, hac_t, line, table, z_history

MIN_EXPIRY_TRAIN, TEST_FROM = 40, "2023-07-01"


def event_sessions(days):
    """{session: event}. 'next' events move to the first session after their date."""
    out, days = {}, np.array(sorted(days))
    for r in pd.read_csv(HERE / "event_days.csv").itertuples():
        i = np.searchsorted(days, r.date, side="right" if r.session == "next" else "left")
        if i < len(days) and (r.session == "next" or days[i] == r.date):
            out[days[i]] = r.event
    return out


def regress(X, y, m2, group_scale, min_train):
    """Walk-forward variance forecast, scaled like the baseline. group_scale: rows used for the scale."""
    ok = np.isfinite(X).all(axis=1)
    out = np.full(len(X), np.nan)
    for i in range(len(X)):
        tr = np.flatnonzero(ok[:i])
        if not ok[i] or len(tr) < min_train:
            continue
        b = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        g = tr[group_scale[tr]]
        out[i] = np.exp(X[i] @ b) * m2[g].mean() / np.exp(X[g] @ b).mean()
    return out


def forecasts(s, expiry):
    """Variance forecasts on every session: the baseline and the two variants, which differ on expiry days only."""
    x = features(s)
    f = pd.DataFrame({"baseline": walk_forward(s, x)})
    y, m2 = np.log(s.rv_window + EPS), s.move ** 2
    e = s[expiry]
    past = e.rv_window.shift(1)
    xe = pd.DataFrame({"one": 1.0, "d": np.log(past), "w": np.log(past.rolling(4).mean()), "m": np.log(past.rolling(12).mean()),
                       "gap": x.gap[expiry], "vix": x.vix[expiry]})
    every = np.ones(len(s), bool)
    f["expiry_history"] = pd.Series(regress(xe.to_numpy(), y[expiry].to_numpy(), m2[expiry].to_numpy(), every[:len(e)], MIN_EXPIRY_TRAIN), index=e.index)
    f["expiry_level"] = regress(x.assign(e=expiry.astype(float)).to_numpy(), y.to_numpy(), m2.to_numpy(), every, 200)
    for c in ("expiry_history", "expiry_level"):
        f[c] = f[c].where(expiry).fillna(f.baseline)
    return f


def main():
    s, h, p = sessions(), z_history(), build_panel()
    days = set(s.index)
    listed = set(h.index[h.expiry_day])
    n = pd.DatetimeIndex(sorted(days))
    for t in pd.date_range("2022-01-06", h.index[0], freq="W-THU", inclusive="left"):     # 2022: Thursday or the session before
        listed.add(str(n[n <= t][-1].date()))
    expiry = pd.Series(s.index.isin(listed), index=s.index)
    f = forecasts(s, expiry)
    chk = (np.sqrt(f.baseline) / h.sd - 1).abs().max()
    print(f"A. baseline reproduced, largest difference {chk:.1e}")
    t = s.index[(s.index >= TEST_FROM) & expiry]
    k = (s.move[t] ** 2).mean() / s.rv_window[t].mean()
    err = {c: qlike(s.rv_window[t] * k, f.loc[t, c]) for c in f}
    res = {}
    for c in f:
        z2 = s.move[t] ** 2 / f.loc[t, c]
        tv = hac_t(err["baseline"] - err[c])[1] if c != "baseline" else np.nan
        res[c] = {"expiry_days": len(t), "QLIKE": err[c].mean(), "t": tv, "p": 1 - norm.cdf(tv), "mean_z2": z2.mean(),
                  "corr": np.log(f.loc[t, c]).corr(np.log(s.rv_window[t])), "avg_SD_%": 100 * np.sqrt(f.loc[t, c]).mean()}
    r = pd.DataFrame(res).T
    o = r.p.dropna().sort_values()
    r["p_holm"] = np.minimum(1, np.maximum.accumulate(o * np.arange(len(o), 0, -1)))
    r["keep"] = r.p_holm < 0.05
    print(r.round(4).to_string())
    print("QLIKE by year\n", pd.DataFrame(err).groupby(t.str[:4]).mean().round(3).T.to_string())
    print(f"average 09:20-15:15 variance, expiry days / other days: {s.rv_window[(s.index >= TEST_FROM) & expiry].mean() / s.rv_window[(s.index >= TEST_FROM) & ~expiry].mean():.2f}")

    print("\nB. event days")
    ev = event_sessions(days)
    z2 = h.z ** 2
    is_ev = pd.Series(h.index.isin(list(ev)), index=h.index)
    g = np.random.default_rng(3)
    for lab, use in (("all history", h.index >= "2022"), ("trading period", h.index >= "2024-10-01")):
        a, b = z2[use & is_ev], z2[use & ~is_ev]
        pool = z2[use].to_numpy()
        perm = np.array([(lambda q: q[:len(a)].mean() - q[len(a):].mean())(g.permutation(pool)) for _ in range(10000)])
        print(f"{lab}: {len(a)} event days, z squared {a.mean():.2f} (median {a.median():.2f}) against {b.mean():.2f} ({b.median():.2f}) on others, p = {(perm >= a.mean() - b.mean()).mean():.3f}")
    print(z2[is_ev].groupby([ev[d] for d in z2.index[is_ev]]).agg(["size", "mean", "median"]).round(2).to_string())

    print("\ntrading results")
    base = choose(table(p, h))
    out = {"baseline": base, "baseline, no events": base[~base.date.isin(ev)]}
    for c in ("expiry_history", "expiry_level"):
        sd = np.sqrt(f[c]).reindex(h.index).round(8)
        h2 = h.assign(sd=sd, z=h.move / sd)
        p2 = p.assign(sd=sd.reindex(p.index), z=h2.z.reindex(p.index))
        x = choose(table(p2, h2))
        out[c] = x
        out[c + ", no events"] = x[~x.date.isin(ev)]
    print(pd.DataFrame({a: line(b, p.index) for a, b in out.items()}).round(1).T.to_string())
    for a, b in list(out.items())[1:]:
        d = daily(b, p.index) - daily(base, p.index)
        lo, hi = block_ci(d)
        print(f"{a:28s} change in daily return on max loss {100 * d.mean():+.3f}%  (95% {100 * lo:+.3f} to {100 * hi:+.3f})  {'better' if lo > 0 else 'worse' if hi < 0 else 'no reliable difference'}")
    x = base[base.date.isin(ev)]
    print("baseline trades on event days:\n", x.assign(event=x.date.map(ev))[["date", "event", "left", "structure", "ev", "net"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
