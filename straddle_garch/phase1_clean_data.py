"""Phase 1, step 2 - turn the raw Upstox files into clean, checked tables. No network needed.

Reads  data/raw/   (written by phase1_get_data.py, never edited)
Writes data/clean/ nifty_daily.csv, india_vix_daily.csv, options_eod.csv, atm_straddle_daily.csv, DATA_DICTIONARY.md

Rules: raw data is never changed, rows are flagged instead of silently dropped, and nothing is filled or guessed.
The script stops with an error if a hard check fails.
"""
import hashlib
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from phase1_get_data import DATA, HERE, MIN_SESSIONS_LEFT, RAW, load_index, make_plan

CLEAN = DATA / "clean"
RISK_FREE = 0.065       # assumption; only discounts over about a month, so it barely affects IV
MIN_LOTS = 100          # fewer lots than this in either leg = "thin"
MAX_PARITY_GAP = 0.005  # implied forward more than 0.5% of spot away from the same day's other strikes

# Sessions shorter than a normal 375-minute day, so their high-low range is not comparable.
SHORT_VERIFIED = ["2022-10-24", "2023-11-12", "2024-03-02", "2024-05-18", "2024-11-01", "2025-10-21", "2026-11-08"]
SHORT_ASSUMED = [       # Diwali Muhurat and Saturday test sessions before 1-min data begins (2022)
    "2010-02-06", "2010-11-05", "2011-10-26", "2012-01-07", "2012-03-03", "2012-04-28", "2012-09-08", "2012-11-13",
    "2013-05-11", "2013-11-03", "2014-03-22", "2014-10-23", "2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07",
    "2019-10-27", "2020-11-14", "2021-11-04"]


def read(f):
    return json.loads(f.read_text())


def clean_vix(v):
    """Upstox has two different candles for three days in 2015. Keep the one whose close is nearest the next day's open."""
    next_open = v.open.groupby(level=0).first().shift(-1).reindex(v.index)
    v = v.assign(gap=(v.close - next_open).abs()).reset_index().sort_values(["date", "gap"])
    return v.drop_duplicates("date").set_index("date").drop(columns="gap")


def vwap_closes():
    """{(expiry, strike, side, day): average price over the session's last 30 minutes} from 1-minute candles."""
    bars, end = {}, defaultdict(str)
    for f in (RAW / "minute").glob("*/*.json"):
        k, side = f.stem.split("_")
        by = defaultdict(list)
        for c in read(f)["candles"]:
            by[c[0][:10]].append((c[0][11:16], c[4], c[5]))
        for day, b in by.items():
            bars[f.parent.name, int(k), side, day] = b
            end[day] = max(end[day], max(x[0] for x in b))
    out = {}
    for key, b in bars.items():
        h, m = map(int, end[key[3]].split(":"))
        s = h * 60 + m - 29
        w = [(p, v) for t, p, v in b if t >= f"{s // 60:02d}:{s % 60:02d}" and v > 0]
        if w:
            out[key] = round(sum(p * v for p, v in w) / sum(v for _, v in w) / 0.05) * 0.05
    return out


def options_table(plan):
    """One row per contract per day."""
    vwap, rows, method_gap = vwap_closes(), [], []
    for e, g in plan.groupby("expiry"):
        e = str(e.date())
        meta = {(int(c["strike_price"]), c["instrument_type"]): c for c in read(RAW / "contracts" / f"{e}.json")}
        for k in sorted(g.strike.unique()):
            for side in ("CE", "PE"):
                by = defaultdict(list)
                for c in read(RAW / "candles" / e / f"{k}_{side}.json")["candles"]:
                    by[c[0][:10]].append(c)
                for day, cs in by.items():
                    c = min(cs)                              # 00:00 (official) sorts before 03:30 / 09:15 (last trade)
                    v30 = vwap.get((e, k, side, day))
                    close, src = c[4], "official"
                    if c[0][11:16] != "00:00":
                        close, src = (v30, "vwap_30min") if v30 else (c[4], "last_trade")
                    elif v30 and c[5] > 0:
                        method_gap.append(abs(v30 - c[4]) / c[4])
                    m = meta[k, side]
                    rows.append((day, e, k, side, c[1], c[2], c[3], close, c[5], c[6], m["lot_size"], src, m["instrument_key"]))
    o = pd.DataFrame(rows, columns=["date", "expiry", "strike", "option_type", "open", "high", "low", "close", "volume",
                                    "open_interest", "lot_size", "close_source", "instrument_key"])
    o["date"], o["expiry"] = pd.to_datetime(o.date), pd.to_datetime(o.expiry)
    for c in ("volume", "open_interest", "lot_size"):
        o[c] = o[c].astype("int64")
    o["close"] = o.close.round(2)
    return o.sort_values(["date", "expiry", "strike", "option_type"]).reset_index(drop=True), pd.Series(method_gap)


def add_quality(o, nifty):
    """quality = ok | thin | stale | parity_break | one_leg. Same value on the call and the put of a strike."""
    key = ["date", "expiry", "strike"]
    w = o.pivot(index=key, columns="option_type", values=["close", "volume"])
    lot = o.groupby(key).lot_size.first()
    lots = (w["volume"].min(axis=1, skipna=False) / lot).rename("lots")
    d = w.index.to_frame(index=False)
    t = (d.expiry - d.date).dt.days.to_numpy() / 365
    fwd = d.strike.to_numpy() + (w["close"].CE - w["close"].PE).to_numpy() * np.exp(RISK_FREE * t)
    s = pd.DataFrame({"fwd": fwd, "lots": lots.to_numpy()}, index=w.index)
    ref = s[s.lots >= MIN_LOTS].groupby(level=["date", "expiry"]).fwd.median().rename("ref")
    s = s.join(ref, on=["date", "expiry"])
    gap = (s.fwd - s.ref).abs() / nifty.close.reindex(s.index.get_level_values("date")).to_numpy()
    s["quality"] = np.select([s.lots.isna(), s.lots == 0, gap > MAX_PARITY_GAP, s.lots < MIN_LOTS],
                             ["one_leg", "stale", "parity_break", "thin"], "ok")
    return o.join(s.quality, on=key)


def implied_vol(c, p, k, t):
    """IV of the straddle. Forward from put-call parity, then Black-76, so call IV = put IV by construction."""
    if not (c > 0 and p > 0 and t > 0):
        return np.nan
    disc = np.exp(-RISK_FREE * t)
    f = k + (c - p) / disc

    def price(s):
        d1 = (np.log(f / k) + s * s * t / 2) / (s * np.sqrt(t))
        return disc * (f * norm.cdf(d1) - k * norm.cdf(d1 - s * np.sqrt(t))) - c
    try:
        return brentq(price, 1e-3, 5)
    except ValueError:
        return np.nan


def straddle_table(plan, o, nifty):
    key = ["date", "expiry", "strike"]
    w = o.pivot(index=key, columns="option_type", values=["close", "volume"])
    w.columns = [f"{'call' if b == 'CE' else 'put'}_{a}" for a, b in w.columns]
    info = o.groupby(key).agg(lot_size=("lot_size", "first"), quality=("quality", "first"))
    a = plan.merge(w.join(info).reset_index(), on=key, how="left")
    a["quality"] = a.quality.fillna("missing")
    a["days_to_expiry"] = (a.expiry - a.date).dt.days
    a["iv"] = [implied_vol(r.call_close, r.put_close, r.strike, r.days_to_expiry / 365) for r in a.itertuples()]
    a["iv"] = a.iv.round(6)
    a["nifty_close"] = nifty.close.reindex(a.date).to_numpy()
    for c in ("call_volume", "put_volume", "lot_size"):
        a[c] = a[c].astype("Int64")
    return a[["date", "expiry", "days_to_expiry", "strike", "nifty_close", "call_close", "put_close", "call_volume",
              "put_volume", "lot_size", "iv", "quality"]]


def checks(nifty, vix, o, a, method_gap):
    """Returns (text lines, list of hard failures)."""
    lines, fail = [], []

    def hard(name, n):
        lines.append(f"| {name} | {'PASS' if n == 0 else 'FAIL'} | {n} |")
        if n:
            fail.append(name)

    def info(name, v):
        lines.append(f"| {name} | info | {v} |")

    hard("NIFTY: duplicate dates", int(nifty.index.duplicated().sum()))
    hard("NIFTY: missing or non-positive prices", int((~(nifty[["open", "high", "low", "close"]] > 0)).any(axis=1).sum()))
    hard("NIFTY: high/low inconsistent with open/close",
         int(((nifty.high < nifty[["open", "close"]].max(axis=1)) | (nifty.low > nifty[["open", "close"]].min(axis=1))).sum()))
    wk = pd.bdate_range(nifty.index[0], nifty.index[-1]).difference(nifty.index)
    hol = pd.to_datetime(pd.read_csv(HERE / "nse_holidays_2023_onward.csv").date)
    hard("NIFTY: weekdays without data since 2023 that are not NSE holidays", len(wk[wk.year >= 2023].difference(hol)))
    info("NIFTY: weekdays without data before 2023 (Upstox has no holiday list for these years)", int((wk.year < 2023).sum()))
    info("NIFTY: short sessions (flagged)", int((nifty.session_type != "full").sum()))

    hard("India VIX: duplicate dates or non-positive closes", int(vix.index.duplicated().sum() + (~(vix.close > 0)).sum()))
    info("India VIX: NIFTY sessions without a VIX value", len(nifty.index.difference(vix.index)))

    hard("Options: duplicate contract-days", int(o.duplicated(["date", "instrument_key"]).sum()))
    hard("Options: missing or non-positive prices", int((~(o[["open", "high", "low", "close"]] > 0)).any(axis=1).sum()))
    hard("Options: dates that are not NIFTY sessions", int((~o.date.isin(nifty.index)).sum()))
    hard("Options: dates after expiry", int((o.date > o.expiry).sum()))
    hard("Options: more than one lot size in an expiry", int((o.groupby("expiry").lot_size.nunique() > 1).sum()))
    hard("Options: high below low", int((o.high < o.low).sum()))
    t = o[o.volume > 0]
    info("Options: traded days with close outside the day's high-low", f"{int(((t.close > t.high + .051) | (t.close < t.low - .051)).sum())} of {len(t)}")
    info("Options: close_source", o.close_source.value_counts().to_dict())
    info("Options: computed 30-min close vs official close, same contract-day (median / 95th pct gap)",
         f"{method_gap.median():.2%} / {method_gap.quantile(.95):.2%} (n={len(method_gap)})")
    info("Options: quality", o.quality.value_counts().to_dict())

    hard("Straddles: duplicate dates", int(a.date.duplicated().sum()))
    ok = a[a.quality == "ok"]
    hard("Straddles: ok days without IV", int(ok.iv.isna().sum()))
    info("Straddles: quality", a.quality.value_counts().to_dict())
    q = o.drop_duplicates(["date", "expiry", "strike"]).set_index(["date", "expiry", "strike"]).quality
    d = nifty.index
    ex = [q.get((d[d.get_loc(r.date) + MIN_SESSIONS_LEFT], r.expiry, r.strike), "missing") for r in ok.itertuples()]
    info(f"Straddles: quality of the same strike {MIN_SESSIONS_LEFT} sessions after each ok day", pd.Series(ex).value_counts().to_dict())
    info("Straddles: IV min / median / max", f"{ok.iv.min():.1%} / {ok.iv.median():.1%} / {ok.iv.max():.1%}")
    return lines, fail


DICTIONARY = """# Data dictionary

Source: Upstox API. Built by `phase1_get_data.py` (download) and `phase1_clean_data.py` (clean). Raw files are in `../raw/`.
Dates are YYYY-MM-DD in IST. Prices are in index points / rupees per unit. IV is an annual decimal (0.13 = 13%).

## nifty_daily.csv - one row per session
| Column | Meaning |
|---|---|
| date, open, high, low, close | NIFTY 50 index |
| session_type | `full`; `short` = confirmed with 1-minute data; `short_assumed` = Muhurat or Saturday test session before 2022, length not confirmed |

## india_vix_daily.csv - one row per session
India VIX open, high, low and close, in percent (13 = 13% a year).

## options_eod.csv - one row per contract per day (every strike the strategy could hold)
| Column | Meaning |
|---|---|
| date, expiry, strike, option_type | Contract; CE = call, PE = put; monthly expiries only |
| open, high, low, close, volume, open_interest | Volume and open interest in units, not lots |
| lot_size | From the contract's own record |
| close_source | `official` = exchange close; `vwap_30min` = computed from the last 30 minutes of 1-minute data because Upstox gave only a last traded price; `last_trade` = no trade in those 30 minutes |
| quality | `ok`; `thin` = under {lots} lots in a leg; `stale` = a leg did not trade; `parity_break` = call and put prices disagree with that day's other strikes by over {gap:.1%}; `one_leg` = only one side has a price |
| instrument_key | Upstox identifier |

## atm_straddle_daily.csv - one row per session: the straddle the strategy would look at
The strike is nearest to the NIFTY close. The expiry is the nearest monthly with at least {left} sessions left.
`iv` uses the forward implied by put-call parity and Black-76 with a {rf:.1%} interest rate (assumption), so call and put IV are equal.
`quality` is as above, plus `missing` = Upstox has no price. **Only trade rows where quality is `ok`.**

## Known limits
- Upstox's expired options start in October 2024, and it has no prices for the December 2024 expiry.
- These are closing prices with no bid/ask, so real fills will be worse. Phase 4 must include costs and slippage.
- Official option closes are 30-minute averages, not prices anyone could trade at exactly.

## Checks
| Check | Result | Count / value |
|---|---|---|
{checks}

## Files
| File | Rows | SHA-256 |
|---|---|---|
{files}
"""


def main():
    nifty = load_index("nifty_daily")
    vix = clean_vix(load_index("india_vix"))
    expiries = read(RAW / "expiries.json")
    plan = make_plan(nifty, expiries)
    nifty["session_type"] = "full"
    nifty.loc[nifty.index.isin(pd.to_datetime(SHORT_VERIFIED)), "session_type"] = "short"
    nifty.loc[nifty.index.isin(pd.to_datetime(SHORT_ASSUMED)), "session_type"] = "short_assumed"
    o, method_gap = options_table(plan)
    o = add_quality(o, nifty)
    a = straddle_table(plan, o, nifty)
    lines, fail = checks(nifty, vix, o, a, method_gap)
    print("\n".join(lines))
    if fail:
        raise SystemExit(f"\nHARD CHECKS FAILED, nothing written: {fail}")

    CLEAN.mkdir(exist_ok=True)
    files = []
    for name, df in (("nifty_daily.csv", nifty.reset_index()), ("india_vix_daily.csv", vix.reset_index()),
                     ("options_eod.csv", o), ("atm_straddle_daily.csv", a)):
        df.to_csv(CLEAN / name, index=False, date_format="%Y-%m-%d", lineterminator="\n")
        files.append(f"| {name} | {len(df)} | `{hashlib.sha256((CLEAN / name).read_bytes()).hexdigest()}` |")
    (CLEAN / "DATA_DICTIONARY.md").write_text(DICTIONARY.format(
        lots=MIN_LOTS, gap=MAX_PARITY_GAP, left=MIN_SESSIONS_LEFT, rf=RISK_FREE, checks="\n".join(lines),
        files="\n".join(files)), encoding="utf-8")
    print("\nwritten:", *[f.split("|")[1].strip() for f in files])


if __name__ == "__main__":
    main()
