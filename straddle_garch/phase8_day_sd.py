"""Phase 8, step 1 - forecast NIFTY's standard deviation from 09:20 to 15:15, using 1-minute data.

Every z-score, probability and expected value in step 2 depends on this number, so it is tested alone first.
No option price or trading result is used here.

  Model    log(variance of the window) regressed on the logs of: yesterday's, the last 5 days' and the last 22 days'
           realised variance, the overnight gap squared, and yesterday's India VIX squared.
           Refitted every day on all earlier days only (at least 200).
  Scale    multiplied by average squared window move / average forecast, also from earlier days only, so it predicts
           the size of the move from 09:20 to 15:15.
  Test     Jan 2023 to Sep 2024, before any option data. Gate, set before seeing results: it must have a lower QLIKE
           error than both GARCH and the last 21 days' volatility, otherwise the project stops here.

  python phase8_day_sd.py --download    NIFTY 1-minute data, Jan 2022 to Sep 2024 (needs the token file)
  python phase8_day_sd.py
Writes data/day_sd.csv: date, forecast standard deviation of the window (as a fraction), and the actual move
"""
import json
import sys

import numpy as np
import pandas as pd

import phase1_get_data as up
from phase1_get_data import DATA, NIFTY, q
from phase3_garch import BACKTEST_START, fit
from phase2_volatility import WINDOW
from phase7_get_intraday import INTRADAY

START, END, TEST_START = "2022-01-01", "2024-09-30", "2023-01-01"
MIN_TRAIN = 200
EPS = 1e-8


def download():
    up.load_accounts()
    jobs = []
    for m in pd.period_range(START, END, freq="M"):
        f = INTRADAY / "nifty" / f"{m}.json"
        if not f.exists():
            jobs.append((f, f"/v3/historical-candle/{q(NIFTY)}/minutes/1/{m.end_time.date()}/{m.start_time.date()}"))
    up.run_all(jobs)
    print(f"{len(jobs)} months downloaded")


def sessions():
    """One row per full session: prices and realised variances from 1-minute bars."""
    n = pd.read_csv(DATA / "clean" / "nifty_daily.csv", index_col="date")
    rows = []
    for f in sorted((INTRADAY / "nifty").glob("*.json")):
        by = {}
        for c in json.loads(f.read_text())["candles"]:
            by.setdefault(c[0][:10], {})[c[0][11:16]] = (c[1], c[4])
        for d, b in by.items():
            if d not in n.index or n.session_type[d] != "full" or not {"09:19", "09:20", "15:15"} <= b.keys():
                continue
            t = sorted(b)
            at = lambda h: b[h][0]
            grid = [m for m in t if int(m[3:]) % 5 == 0 and m <= "15:29"]
            px = np.log([at(m) for m in grid] + [b["15:29"][1] if "15:29" in b else b[t[-1]][1]])
            win = np.log([at(m) for m in grid if "09:20" <= m <= "15:15"])
            rows.append((d, b["09:19"][1], at("09:20"), at("15:15"), np.log(at("09:15") / n.close.shift(1)[d]),
                         (np.diff(px) ** 2).sum(), (np.diff(win) ** 2).sum()))
    s = pd.DataFrame(rows, columns=["date", "spot", "s_in", "s_out", "gap", "rv_day", "rv_window"]).set_index("date").sort_index()
    s["move"] = np.log(s.s_out / s.s_in)
    return s


def features(s):
    vix = pd.read_csv(DATA / "clean" / "india_vix_daily.csv", index_col="date").close
    prev = vix.shift(1).reindex(s.index).ffill()
    past = s.rv_day.shift(1)
    x = pd.DataFrame({"one": 1.0, "d": np.log(past), "w": np.log(past.rolling(5).mean()), "m": np.log(past.rolling(22).mean()),
                      "gap": np.log(s.gap ** 2 + 1e-6), "vix": np.log((prev / 100) ** 2 / 252)}, index=s.index)
    return x


def walk_forward(s, x):
    """Forecast variance of the 09:20-15:15 move for each day, from earlier days only."""
    y = np.log(s.rv_window + EPS)
    ok = x.notna().all(axis=1).to_numpy()
    X, Y, M = x.to_numpy(), y.to_numpy(), s.move.to_numpy() ** 2
    out = np.full(len(s), np.nan)
    for i in range(len(s)):
        tr = np.flatnonzero(ok[:i])
        if not ok[i] or len(tr) < MIN_TRAIN:
            continue
        b = np.linalg.lstsq(X[tr], Y[tr], rcond=None)[0]
        out[i] = np.exp(X[i] @ b) * M[tr].mean() / np.exp(X[tr] @ b).mean()
    return pd.Series(out, index=s.index)


def benchmarks(s):
    """GARCH one day ahead and the last 21 days' variance, scaled to the window with the same earlier-days-only rule."""
    n = pd.read_csv(DATA / "clean" / "nifty_daily.csv", index_col="date")
    v = pd.read_csv(DATA / "volatility_daily.csv", index_col="date").average
    c, r2 = n.close.to_numpy(), np.log(n.close).diff() ** 2
    g = {}
    for d in s.index:
        i = n.index.get_loc(d)
        g[d] = fit(np.diff(np.log(c[i - WINDOW:i])), v.iloc[v.index.get_loc(n.index[i - 1])] ** 2 / 252)[2]
    raw = pd.DataFrame({"garch": pd.Series(g), "last_21_days": r2.rolling(21).mean().shift(1).reindex(s.index)})
    m2 = (s.move ** 2).shift(1).expanding(MIN_TRAIN).mean()
    return raw.apply(lambda k: k * m2 / k.shift(1).expanding(MIN_TRAIN).mean())


def qlike(actual, forecast):
    r = actual / forecast
    return r - np.log(r) - 1


def main():
    if "--download" in sys.argv[1:]:
        return download()
    s = sessions()
    s["var"] = walk_forward(s, features(s))
    s["sd"] = np.sqrt(s["var"])
    s[["spot", "s_in", "s_out", "move", "sd"]].round(8).to_csv(DATA / "day_sd.csv", lineterminator="\n")
    t = s.loc[TEST_START:BACKTEST_START].copy()
    t = t.join(benchmarks(s.loc[:BACKTEST_START]))
    t = t.dropna()
    k = (t.move ** 2).mean() / t.rv_window.mean()                    # puts realised variance on the scale of the move
    err = {m: qlike(t.rv_window * k, t[c]) for m, c in (("1-minute model", "var"), ("garch", "garch"), ("last_21_days", "last_21_days"))}
    print(f"Test {t.index[0]} -> {t.index[-1]}, {len(t)} sessions")
    for m, c in (("1-minute model", "var"), ("garch", "garch"), ("last_21_days", "last_21_days")):
        d = err[m] - err["1-minute model"]
        tv = d.mean() / d.std() * len(d) ** .5 if m != "1-minute model" else 0
        print(f"  {m:15s} QLIKE {err[m].mean():.3f}   correlation {t.rv_window.corr(t[c]):.2f}   worse than model by {d.mean():.3f} (t={tv:.1f})")
    z = t.move / t.sd
    print("\nz = move / forecast SD, against the normal curve")
    print(f"  mean {z.mean():+.2f}, sd {z.std():.2f}, kurtosis {z.kurt() + 3:.1f} (normal 3.0)")
    for a, p in ((0.5, .3829), (1, .6827), (2, .9545), (3, .9973)):
        print(f"  within {a} SD: actual {(z.abs() <= a).mean():.1%}   normal {p:.1%}")


if __name__ == "__main__":
    main()
