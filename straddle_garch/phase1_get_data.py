"""Phase 1, step 1 - download the raw data from Upstox into data/raw/. Then run phase1_clean_data.py.

  python phase1_get_data.py       resumable: files already downloaded are skipped

Tokens: file named by env var UPSTOX_TOKEN_FILE, else <project>/upstox_token.txt. One token per line;
the work is shared between them, each kept inside its own rate limit. Tokens are never printed.
"""
import datetime as dt
import json
import os
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = DATA / "raw"
API = "https://api.upstox.com"
NIFTY = "NSE_INDEX|Nifty 50"
VIX = "NSE_INDEX|India VIX"

STRIKE_STEP = 50
MIN_SESSIONS_LEFT = 5     # a trade is held about 5 sessions, so roll to the next monthly expiry before that
MIN_INTERVAL = 0.2        # seconds between requests per token = 300/min (limits: 50/s, 500/min, 2,000 per 30 min)
MAX_PER_TOKEN = 1800      # stop before the 30-minute limit; run again later to resume
WORKERS_PER_TOKEN = 4


# ---------------------------------------------------------------- Upstox
def q(s):
    return urllib.parse.quote(s, safe="")


class Account:
    """One token with its own throttle."""
    def __init__(self, tok):
        self.headers = {"Authorization": f"Bearer {tok}", "Accept": "application/json"}
        self.lock, self.next_at, self.n = threading.Lock(), 0.0, 0

    def wait_turn(self):
        with self.lock:
            if self.n >= MAX_PER_TOKEN:
                raise RuntimeError("per-token request cap reached; run again in 30 minutes to resume")
            self.n += 1
            at = max(time.time(), self.next_at)
            self.next_at = at + MIN_INTERVAL
        time.sleep(max(0.0, at - time.time()))


ACCOUNTS = []


def load_accounts():
    f = Path(os.environ.get("UPSTOX_TOKEN_FILE", HERE.parent / "upstox_token.txt"))
    if not f.exists():
        raise SystemExit(f"Upstox token file not found: {f}")
    ACCOUNTS.extend(Account(t) for t in f.read_text().split())


def get(path, acc=0):
    a = ACCOUNTS[acc % len(ACCOUNTS)]
    for attempt in range(6):
        a.wait_turn()
        try:
            r = requests.get(API + path, timeout=30, headers=a.headers)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 200:
            return r.json()["data"]
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(60, 2 ** (attempt + 1)))
            continue
        raise RuntimeError(f"Upstox HTTP {r.status_code} (account {acc % len(ACCOUNTS) + 1}): {r.text[:300]}")
    raise RuntimeError("Upstox: retries exhausted (run again to resume)")


def cached(file, path, refresh=False, acc=0):
    """Download once, then read from disk."""
    if refresh or not file.exists():
        data = get(path, acc)
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp")        # so an interrupted run never leaves half a file
        tmp.write_text(json.dumps(data))
        tmp.replace(file)
    return json.loads(file.read_text())


# ---------------------------------------------------------------- pieces
def fetch_indices():
    today = dt.date.today()
    for a, b in (("2010-01-01", "2019-12-31"), ("2020-01-01", str(today))):
        for name, key in (("nifty_daily", NIFTY), ("india_vix", VIX)):
            cached(RAW / f"{name}_from_{a[:4]}.json", f"/v3/historical-candle/{q(key)}/days/1/{b}/{a}", refresh=True)


def load_index(name):
    """Raw daily candles of nifty_daily or india_vix as a table. A candle fetched before 16:00 on its own day is not final, so it is dropped."""
    rows = []
    for f in sorted(RAW.glob(f"{name}_from_*.json")):
        got = dt.datetime.fromtimestamp(f.stat().st_mtime)
        rows += [c[:5] for c in json.loads(f.read_text())["candles"] if c[0][:10] < str(got.date()) or got.hour >= 16]
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close"])
    df["date"] = pd.to_datetime(df.date.str[:10])
    return df.set_index("date").sort_index()


def make_plan(nifty, expiries):
    """Which monthly contract the strategy looks at on each day, and its ATM strike at that day's NIFTY close."""
    s = pd.Series(sorted(pd.to_datetime(expiries)))
    m = s.groupby(s.dt.to_period("M")).max()                                  # monthly = last expiry of the month
    monthlies = list(m[m.index < nifty.index[-1].to_period("M")])             # the current month may still be live
    days, rows = nifty.index, []
    pos = {e: days.searchsorted(e, side="right") - 1 for e in monthlies}      # last session on or before expiry
    for i in range(days.searchsorted(monthlies[0] - pd.Timedelta(days=35)), len(days)):
        e = next((x for x in monthlies if pos[x] - i >= MIN_SESSIONS_LEFT), None)
        if e is None:
            break
        rows.append((days[i], e, int(np.floor(nifty.close.iloc[i] / STRIKE_STEP + 0.5) * STRIKE_STEP)))
    return pd.DataFrame(rows, columns=["date", "expiry", "strike"])


# ---------------------------------------------------------------- download
def lacks_official_close(file):
    """Official daily closes are stamped 00:00. Some days only have a last-traded-price candle (09:15 or 03:30)."""
    stamps = {}
    for c in json.loads(file.read_text())["candles"]:
        stamps.setdefault(c[0][:10], set()).add(c[0][11:16])
    return any("00:00" not in s for s in stamps.values())


def run_all(jobs):
    """jobs: list of (file, path). Alternate them between the accounts."""
    with ThreadPoolExecutor(WORKERS_PER_TOKEN * len(ACCOUNTS)) as ex:
        futures = [ex.submit(cached, f, path, False, i) for i, (f, path) in enumerate(jobs)]
        try:
            for x in futures:
                x.result()
        except Exception as err:
            ex.shutdown(cancel_futures=True)
            raise SystemExit(str(err))


def download(plan):
    groups = [(str(e.date()), str(g.date.min().date()), sorted(g.strike.unique())) for e, g in plan.groupby("expiry")]
    run_all([(RAW / "contracts" / f"{e}.json",
              f"/v2/expired-instruments/option/contract?instrument_key={q(NIFTY)}&expiry_date={e}") for e, _, _ in groups])
    day, minute, missing = [], [], []
    for e, start, strikes in groups:
        con = json.loads((RAW / "contracts" / f"{e}.json").read_text())
        con = {(int(c["strike_price"]), c["instrument_type"]): c["instrument_key"] for c in con}
        for name, key in ((f"{k}_{s}.json", con.get((int(k), s))) for k in strikes for s in ("CE", "PE")):
            if key is None:
                missing.append(f"{e}/{name}")
                continue
            url = f"/v2/expired-instruments/historical-candle/{q(key)}/INTERVAL/{e}/{start}"
            day.append((RAW / "candles" / e / name, url.replace("INTERVAL", "day")))
            minute.append((RAW / "minute" / e / name, url.replace("INTERVAL", "1minute")))
    run_all([j for j in day if not j[0].exists()])
    need = [m for d, m in zip(day, minute) if lacks_official_close(d[0])]     # 1-min data to compute a comparable close
    run_all([j for j in need if not j[0].exists()])
    print(f"{len(day)} contracts, {len(need)} with 1-min data; not listed by Upstox: {missing or 'none'}; "
          f"requests per account: {[a.n for a in ACCOUNTS]}")


def main():
    load_accounts()
    RAW.mkdir(parents=True, exist_ok=True)
    fetch_indices()
    expiries = cached(RAW / "expiries.json", f"/v2/expired-instruments/expiries?instrument_key={q(NIFTY)}", refresh=True)
    download(make_plan(load_index("nifty_daily"), expiries))


if __name__ == "__main__":
    main()
