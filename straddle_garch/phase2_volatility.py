"""Phase 2 - average of close-to-close, Parkinson and Garman-Klass volatility for NIFTY.

For each session, take the last 4 years (1,008 sessions) up to and including that day's close, group them into
48 "months" of 21 sessions, and estimate volatility three ways. Equal blocks are used instead of calendar months
because a 4-year calendar window nearly always starts and ends with a part-month, so its bars differ in length.

Reads  data/clean/nifty_daily.csv
Writes data/volatility_daily.csv   (annual decimals: 0.13 = 13%)
"""
import numpy as np
import pandas as pd

from phase1_get_data import DATA

BLOCK = 21                       # sessions per month
MONTHS = 48                      # 4 years
WINDOW = BLOCK * MONTHS          # 1,008 = 252 x 4
PER_YEAR = 252 / BLOCK           # 12 months a year


def monthly_bars(ohlc):
    """Last WINDOW daily rows [open, high, low, close] -> MONTHS rows of the same."""
    b = ohlc[-WINDOW:].reshape(MONTHS, BLOCK, 4)
    return np.column_stack([b[:, 0, 0], b[:, :, 1].max(axis=1), b[:, :, 2].min(axis=1), b[:, -1, 3]])


def estimators(bars):
    """Close-to-close, Parkinson and Garman-Klass volatility per bar (not annualised)."""
    o, h, l, c = bars.T
    hl2 = np.log(h / l) ** 2
    co2 = np.log(c / o) ** 2
    close_to_close = np.diff(np.log(c)).std(ddof=1)
    parkinson = np.sqrt(hl2.mean() / (4 * np.log(2)))
    garman_klass = np.sqrt((0.5 * hl2 - (2 * np.log(2) - 1) * co2).mean())
    return close_to_close, parkinson, garman_klass


def volatility_table(nifty):
    x = nifty[["open", "high", "low", "close"]].to_numpy()
    rows = [estimators(monthly_bars(x[: i + 1])) for i in range(WINDOW - 1, len(x))]
    v = pd.DataFrame(rows, columns=["close_to_close", "parkinson", "garman_klass"], index=nifty.index[WINDOW - 1:])
    v *= np.sqrt(PER_YEAR)
    v["average"] = v.mean(axis=1)
    return v


def main():
    nifty = pd.read_csv(DATA / "clean" / "nifty_daily.csv", parse_dates=["date"], index_col="date")
    v = volatility_table(nifty)
    if v.isna().any().any() or not (v > 0).all().all():
        raise SystemExit("invalid volatility values, nothing written")
    v.round(6).to_csv(DATA / "volatility_daily.csv", date_format="%Y-%m-%d", lineterminator="\n")
    print(f"{len(v)} sessions, {v.index[0].date()} -> {v.index[-1].date()}")
    print((v.loc["2024-09-26":"2026-11-16"].describe().loc[["min", "50%", "max"]] * 100).round(2).to_string())


if __name__ == "__main__":
    main()
