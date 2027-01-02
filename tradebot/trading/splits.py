"""Share splits and bonus issues.

After a 2-for-1 split the price halves, but the trades, stops and buy points in the journal are still the
old numbers, so an unadjusted stop looks broken. These functions restate journal entries in today's shares.
The stored entries are never changed. The tracker app does the same in JavaScript (`factor` in tracker/index.html).

A split is {"date": first day at the new price, "ratio": new shares for each old share, "skip": ids of trades that were
written down after it, already in the new shares}.
"""

from __future__ import annotations

import math

import pandas as pd

from ..config import TIMEZONES
from .risk import market_of


def day_of(entry: dict) -> str:
    """The market's own day: a US buy at 1 am in Malaysia belongs to the session of the day before.
    `day` is the date typed or worked out by the app; older entries only have the time `at`."""
    if isinstance(entry.get("day"), str):
        return entry["day"]
    t = pd.Timestamp(entry["at"])
    return (t.tz_convert(TIMEZONES[market_of(entry["symbol"])]) if t.tzinfo else t).date().isoformat()


def factor(splits: list[dict] | None, after: str, trade_id: str | None = None) -> float:
    """New shares for each share held at the end of the day `after`."""
    f = 1.0
    for s in splits or []:
        if s["date"] > after and trade_id not in s.get("skip", ()):
            f *= s["ratio"]
    return f


def merge(a: list[dict] | None, b: list[dict] | None) -> list[dict]:
    """Both lists as one. The newer entry `b` wins, but a `skip` list it does not have is kept."""
    out: dict[str, dict] = {}
    for s in [*(a or []), *(b or [])]:
        out[s["date"]] = {**out.get(s["date"], {}), **s}
    return sorted(out.values(), key=lambda s: s["date"])


def mark_late(trade: dict, trade_id: str, splits: list[dict], close_on) -> None:
    """Fill the `skip` lists for a trade that was written down after a split. Its price, against that day's real close
    (`close_on(day)`, in today's shares), shows whether it is already in the new shares. If the close is unknown,
    the earlier answer stays. Entries without `loggedAt` are only checked for splits large enough to be sure."""
    day, logged = day_of(trade), None
    if isinstance(trade.get("loggedAt"), str):
        logged = day_of({"at": trade["loggedAt"], "symbol": trade["symbol"]})
    seen = [s for s in splits if day < s["date"] <= (logged or "9999")]
    f = math.prod(s["ratio"] for s in seen)
    if f == 1 or (logged is None and max(f, 1 / f) < 1.5):
        return
    close = close_on(day)
    if not close:
        return
    x = math.log(trade["price"] / close / factor(splits, logged or "9999"))
    already = abs(x) < abs(x - math.log(f))
    for s in seen:
        s["skip"] = sorted({*s.get("skip", [])} - {trade_id} | ({trade_id} if already else set()))


def _over(value, f: float):
    return value if value is None or pd.isna(value) else value / f


def adjust_trade(t: dict, splits: list[dict] | None) -> dict:
    """The trade in today's shares. `stopAt` and `targetAt` are the days they were last changed in the app."""
    day = day_of(t)
    f = factor(splits, day, t.get("id"))
    if f == 1:
        return t
    return {**t, "qty": t["qty"] * f, "price": t["price"] / f,
            "target": _over(t.get("target"), factor(splits, max(day, t.get("targetAt") or ""), t.get("id"))),
            "stop": _over(t.get("stop"), factor(splits, max(day, t.get("stopAt") or ""), t.get("id"))), "split": True}


def adjust_decision(d: dict, splits: list[dict] | None) -> dict:
    f = factor(splits, day_of(d)) if d.get("at") else 1.0
    return d if f == 1 else {**d, **{k: _over(d.get(k), f) for k in ("entry", "stop", "price")}}
