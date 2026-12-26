"""Share splits and bonus issues after a trade.

Yahoo rescales every past price when a share is split. A journal keeps what was really bought, so without this
a 1-for-1 bonus issue would look like losing half the position.
"""

from __future__ import annotations

import math
from typing import Callable

import pandas as pd

from ..data.providers import get_provider
from .risk import market_of


def splits(symbol: str) -> pd.Series | None:
    """New shares per old share, by date. None if unknown."""
    if market_of(symbol) == "crypto":
        return None
    try:
        return get_provider("stock").splits(symbol)
    except Exception:
        return None


def _nearer(value: float, reference: float, factor: float) -> bool:
    """Is `value` in old-share units, i.e. closer to reference x factor than to reference?"""
    x = math.log(value / reference)
    return abs(x - math.log(factor)) < abs(x)


def find_splits(trades: pd.DataFrame, prices: Callable, splits: Callable) -> dict[str, dict]:
    """{trade id: {"factor", "stopWas"}} for trades still written in the old share count.

    A trade or stop that was already rewritten by hand is recognised by its price and left alone.
    `stopWas` is set when the stop needs the same change; a later change of the stop cancels it.
    """
    out = {}
    if not len(trades):
        return out
    for symbol, g in trades.groupby("symbol"):
        s = splits(symbol)
        if s is None or not len(s):
            continue
        days = pd.DatetimeIndex([pd.Timestamp(d.date()) for d in s.index])
        close = prices(symbol)
        for t in g.itertuples():
            day = pd.Timestamp(t.ts).normalize()
            factor = float(s[days > day].prod())
            if factor <= 0 or factor == 1:
                continue
            then = close[close.index <= day] if close is not None else ()
            if len(then) and not _nearer(t.price, float(then.iloc[-1]), factor):
                continue
            old_stop = pd.notna(t.stop) and t.stop and _nearer(t.stop, t.price / factor, factor)
            out[str(t.id)] = {"factor": factor, "stopWas": float(t.stop) if old_stop else None}
    return out


def apply_splits(trades: pd.DataFrame, found: dict[str, dict]) -> pd.DataFrame:
    """Trades in today's share count. Their value and fees do not change."""
    if not found or not len(trades):
        return trades
    t = trades.copy()
    for c in ("qty", "price", "stop", "target"):
        t[c] = pd.to_numeric(t[c]).astype(float)
    for i, trade_id in t["id"].astype(str).items():
        a = found.get(trade_id)
        if not a:
            continue
        t.loc[i, "qty"] *= a["factor"]
        t.loc[i, ["price", "target"]] /= a["factor"]
        if a["stopWas"] is not None and t.loc[i, "stop"] == a["stopWas"]:
            t.loc[i, "stop"] /= a["factor"]
    return t
