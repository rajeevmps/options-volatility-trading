"""Effective-date transaction-cost engine. Rates come only from cost_schedule.csv (with source +
verification status per row); nothing is hard-coded here. Brokerage scenario is a parameter.

order_costs(date, side, premium, qty, brokerage_per_order) -> dict of components (Rs) for ONE executed order.
"""
import datetime as dt
from functools import lru_cache
from pathlib import Path
import pandas as pd

SCHED = Path(__file__).with_name("cost_schedule.csv")


@lru_cache(maxsize=1)
def schedule() -> pd.DataFrame:
    s = pd.read_csv(SCHED, dtype=str)
    s["rate"] = s.rate.astype(float)
    s["effective_from"] = pd.to_datetime(s.effective_from).dt.date
    s["effective_to"] = pd.to_datetime(s.effective_to).dt.date
    return s


@lru_cache(maxsize=None)
def rate(component: str, day: dt.date) -> float:
    s = schedule()
    r = s[(s.component == component) & ((s.effective_from.isna()) | (s.effective_from <= day)) &
          ((s.effective_to.isna()) | (s.effective_to >= day))]
    if len(r) != 1:
        raise ValueError(f"{component} on {day}: {len(r)} matching schedule rows (need exactly 1)")
    return float(r.rate.iloc[0])


def order_costs(day: dt.date, side: str, premium: float, qty: int, brokerage_per_order: float, kind: str = "options") -> dict:
    """kind: "options" (premium = option price) or "futures" (premium = futures price)."""
    turnover = premium * qty
    c = {"brokerage": brokerage_per_order,
         "stt": rate("stt_option_sell" if kind == "options" else "stt_futures_sell", day) * turnover if side == "SELL" else 0.0,
         "exchange_txn": rate(f"exchange_txn_nse_{kind}", day) * turnover,
         "ipft": rate(f"ipft_nse_{kind}", day) * turnover,
         "sebi_fee": rate("sebi_turnover_fee", day) * turnover,
         "stamp_duty": rate(f"stamp_duty_{kind}", day) * turnover if side == "BUY" else 0.0}
    c["gst"] = rate("gst", day) * (c["brokerage"] + c["exchange_txn"] + c["sebi_fee"] + c["ipft"])
    c["total"] = sum(c.values())
    return c


if __name__ == "__main__":
    # reconcile with the live Upstox charges API quote (1 lot = 65, premium 100, brokerage 30)
    d = dt.date(2026, 12, 16)
    for side, api_total in (("BUY", 38.33), ("SELL", 47.88)):
        c = order_costs(d, side, 100.0, 65, 30.0)
        print(side, {k: round(v, 2) for k, v in c.items()}, "| API total", api_total, "| diff", round(c["total"] - api_total, 2))
