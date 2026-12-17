"""Phase 7, step 1 - download 1-minute data for the intraday strategy into data/raw/intraday/. Resumable.

  NIFTY 1-minute candles, one file per month
  for each full session: the nearest weekly expiry's ATM call and put, strike nearest to NIFTY at the 09:19 close

  python phase7_get_intraday.py            development period
  python phase7_get_intraday.py --final    final test period (agreed on 17 Dec 2026)

Tokens: same as phase1_get_data.py.
"""
import json
import sys

import pandas as pd

import phase1_get_data as up
from phase1_get_data import DATA, NIFTY, RAW, STRIKE_STEP, q

INTRADAY = RAW / "intraday"
PERIODS = {"development": ("2024-10-01", "2026-05-29"), "final": ("2026-06-01", "2026-12-15")}
STRIKE_TIME = "09:19"


def month_files(period):
    start, end = map(pd.Timestamp, PERIODS[period])
    for m in pd.period_range(start, end, freq="M"):
        a, b = max(m.start_time, start).date(), min(m.end_time, end).date()
        yield INTRADAY / "nifty" / f"{m}.json", f"/v3/historical-candle/{q(NIFTY)}/minutes/1/{b}/{a}"


def plan(period="development"):
    """date, expiry, strike for every full session that has a 09:19 NIFTY bar."""
    spot = {}
    for f, _ in month_files(period):
        for c in json.loads(f.read_text())["candles"]:
            if c[0][11:16] == STRIKE_TIME:
                spot[c[0][:10]] = c[4]
    n = pd.read_csv(DATA / "clean" / "nifty_daily.csv")
    days = n[(n.session_type == "full") & n.date.between(*PERIODS[period])].date
    expiries = sorted(json.loads((RAW / "expiries.json").read_text()))
    rows = [(d, next(e for e in expiries if e >= d), int((spot[d] / STRIKE_STEP + 0.5) // 1 * STRIKE_STEP)) for d in days if d in spot]
    missing = [d for d in days if d not in spot]
    return pd.DataFrame(rows, columns=["date", "expiry", "strike"]), missing


def option_file(expiry, strike, side):
    return INTRADAY / "options" / expiry / f"{strike}_{side}.json"


def main():
    period = "final" if "--final" in sys.argv[1:] else "development"
    up.MIN_INTERVAL, up.WORKERS_PER_TOKEN = 0.15, 8          # 400 a minute per token; the limit is 500
    up.load_accounts()
    up.run_all([j for j in month_files(period) if not j[0].exists()])
    p, missing = plan(period)
    print(f"{len(p)} sessions, {p.expiry.nunique()} expiries, sessions without a {STRIKE_TIME} NIFTY bar: {missing or 'none'}", flush=True)
    lists = {e: INTRADAY / "contracts" / f"{e}.json" for e in p.expiry.unique()}
    up.run_all([(f, f"/v2/expired-instruments/option/contract?instrument_key={q(NIFTY)}&expiry_date={e}")
                for e, f in lists.items() if not f.exists()])
    jobs, unlisted = [], []
    for (e, k), g in p.groupby(["expiry", "strike"]):
        con = {(int(c["strike_price"]), c["instrument_type"]): c["instrument_key"] for c in json.loads(lists[e].read_text())}
        for side in ("CE", "PE"):
            key = con.get((k, side))
            if key is None:
                unlisted.append(f"{e} {k}{side}")
            elif not option_file(e, k, side).exists():
                jobs.append((option_file(e, k, side), f"/v2/expired-instruments/historical-candle/{q(key)}/1minute/{e}/{g.date.min()}"))
    print(f"{len(jobs)} option files to download", flush=True)
    up.run_all(jobs)
    print(f"done; not listed: {unlisted or 'none'}; requests per account: {[a.n for a in up.ACCOUNTS]}")


if __name__ == "__main__":
    main()
