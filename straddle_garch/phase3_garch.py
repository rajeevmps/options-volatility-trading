"""Phase 3 - forecast NIFTY volatility for the next month (21 sessions) with GARCH(1,1).

    variance[t+1] = (1 - alpha - beta) * V + alpha * return[t]^2 + beta * variance[t]

V is the Phase 2 average volatility (squared): the level the forecast is pulled back to, and the starting value.
alpha and beta are refitted every session by maximum likelihood on the last 4 years only. Two versions:
  garch_monthly   47 returns between 21-session months, one step ahead   (as in the reference method)
  garch_daily     1,007 daily returns, average variance of the next 21 sessions

Reads  data/clean/nifty_daily.csv, data/volatility_daily.csv
Writes data/forecast_daily.csv   (annual decimals: 0.13 = 13%)
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from phase1_get_data import DATA
from phase2_volatility import BLOCK, WINDOW

MAX_PERSISTENCE = 0.999
STARTS = [(0.05, 0.90), (0.10, 0.10), (0.20, 0.60)]
BACKTEST_START = "2024-09-26"
WORKERS = 4


def variance_path(a, b, r2, v):
    """Variance for each return, plus the forecast for the next one (last element). Starts at v."""
    shock = (1 - a - b) * v + a * r2
    return np.r_[v, lfilter([1.0], [1.0, -b], shock, zi=[b * v])[0]]


def fit(r, v):
    """Maximum-likelihood alpha and beta for returns r with long-run variance v."""
    r2 = (r - r.mean()) ** 2 / v                     # in units of v, which keeps the optimiser well scaled

    def loss(p):
        h = np.maximum(variance_path(p[0], p[1], r2, 1.0)[:-1], 1e-8)
        return np.mean(np.log(h) + r2 / h)

    best = min((minimize(loss, s, method="SLSQP", bounds=[(0, 1), (0, MAX_PERSISTENCE)],
                         constraints={"type": "ineq", "fun": lambda p: MAX_PERSISTENCE - p[0] - p[1]}) for s in STARTS),
               key=lambda m: m.fun)
    a, b = np.clip(best.x, 0, 1)
    return a, b, variance_path(a, b, r2, 1.0)[-1] * v


def forecast(close, average):
    """One session: closes of the last WINDOW sessions and that day's Phase 2 average (annual)."""
    month_end = close[BLOCK - 1::BLOCK]
    am, bm, next_month = fit(np.diff(np.log(month_end)), average ** 2 * BLOCK / 252)
    v = average ** 2 / 252
    ad, bd, h1 = fit(np.diff(np.log(close)), v)
    k = ad + bd
    mean_21 = v + (h1 - v) * np.mean(k ** np.arange(BLOCK))       # each step closes the gap to v by a factor k
    return np.sqrt(next_month * 252 / BLOCK), np.sqrt(mean_21 * 252), am, bm, ad, bd


def forecast_table(nifty, vol):
    c = nifty.close.to_numpy()
    end = nifty.index.get_indexer(vol.index) + 1
    with ProcessPoolExecutor(WORKERS) as ex:
        rows = list(ex.map(forecast, [c[i - WINDOW:i] for i in end], vol.average.to_numpy(), chunksize=100))
    f = pd.DataFrame(rows, index=vol.index,
                     columns=["garch_monthly", "garch_daily", "alpha_monthly", "beta_monthly", "alpha_daily", "beta_daily"])
    return pd.concat([vol[["average"]], f], axis=1)


def score(nifty, f):
    """Forecast errors against the volatility that followed, only where the outcome falls before the backtest."""
    r2 = np.log(nifty.close).diff() ** 2
    actual = np.sqrt(r2.rolling(BLOCK).sum().shift(-BLOCK) * 252 / BLOCK)
    last = nifty.index[nifty.index.get_loc(pd.Timestamp(BACKTEST_START)) - BLOCK - 1]
    x = f.loc[:last, ["average", "garch_monthly", "garch_daily"]].copy()
    x["last_21_days"] = np.sqrt(r2.rolling(BLOCK).sum() * 252 / BLOCK)
    y = actual.reindex(x.index)
    ratio = (y.to_numpy()[:, None] / x) ** 2
    out = pd.DataFrame({"rmse_points": np.sqrt(((x.sub(y, axis=0)) ** 2).mean()) * 100,
                        "bias_points": x.sub(y, axis=0).mean() * 100,
                        "qlike": (ratio - np.log(ratio) - 1).mean(),
                        "correlation": x.corrwith(y)})
    return out, x, y


def main():
    nifty = pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date")
    vol = pd.read_csv(DATA / "volatility_daily.csv", parse_dates=["date"], index_col="date")
    f = forecast_table(nifty, vol)
    if not np.isfinite(f.to_numpy()).all():
        raise SystemExit("invalid forecasts, nothing written")
    f.round(6).to_csv(DATA / "forecast_daily.csv", date_format="%Y-%m-%d", lineterminator="\n")
    s, x, _ = score(nifty, f)
    print(f"{len(f)} forecasts, {f.index[0].date()} -> {f.index[-1].date()}")
    print(f"Scored on {x.index[0].date()} -> {x.index[-1].date()} ({len(x)} sessions, lower rmse/qlike is better)")
    print(s.round(3).to_string())


if __name__ == "__main__":
    main()
