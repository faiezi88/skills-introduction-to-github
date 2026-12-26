"""Share splits and bonus issues.

After a 2-for-1 split the price halves, but the trades, stops and buy points in the journal are still the
old numbers, so an unadjusted stop looks broken. These functions restate journal entries in today's shares.
The stored entries are never changed. The tracker app does the same in JavaScript (`factor` in tracker/index.html).

A split is {"date": first day at the new price, "ratio": new shares for each old share}.
"""

from __future__ import annotations

import pandas as pd

HOME = "Asia/Kuala_Lumpur"  # entries are dated by the Malaysian day


def day_of(at: str) -> str:
    t = pd.Timestamp(at)
    return (t.tz_convert(HOME) if t.tzinfo else t).date().isoformat()


def factor(splits: list[dict] | None, after: str) -> float:
    """New shares for each share held at the end of the day `after`."""
    f = 1.0
    for s in splits or []:
        if s["date"] > after:
            f *= s["ratio"]
    return f


def merge(a: list[dict] | None, b: list[dict] | None) -> list[dict]:
    return sorted({s["date"]: s for s in [*(a or []), *(b or [])]}.values(), key=lambda s: s["date"])


def _over(value, f: float):
    return value if value is None or pd.isna(value) else value / f


def adjust_trade(t: dict, splits: list[dict] | None) -> dict:
    """The trade in today's shares. `stopAt` is the day the stop was last changed in the app."""
    day = day_of(t["at"])
    f = factor(splits, day)
    if f == 1:
        return t
    return {**t, "qty": t["qty"] * f, "price": t["price"] / f, "target": _over(t.get("target"), f),
            "stop": _over(t.get("stop"), factor(splits, max(day, t.get("stopAt") or ""))), "split": True}


def adjust_decision(d: dict, splits: list[dict] | None) -> dict:
    f = factor(splits, day_of(d["at"])) if d.get("at") else 1.0
    return d if f == 1 else {**d, **{k: _over(d.get(k), f) for k in ("entry", "stop", "price")}}
