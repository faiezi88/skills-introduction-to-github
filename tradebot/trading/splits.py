"""Share splits and bonus issues after a trade.

Yahoo rescales every past price when a share is split. A journal keeps what was really bought, so without this
a 1-for-1 bonus issue would look like losing half the position.
"""

from __future__ import annotations

import math
from typing import Callable

import pandas as pd

from ..config import TIMEZONES
from ..data.providers import get_provider
from .risk import market_of

SMALL = 1.5   # up to 3 new shares for 2: the price alone can not tell which share count a number is in


def splits(symbol: str) -> pd.Series | None:
    """New shares per old share, by date. None if unknown."""
    if market_of(symbol) == "crypto":
        return None
    try:
        return get_provider("stock").splits(symbol)
    except Exception:
        return None


def _given(x) -> bool:
    return x is not None and pd.notna(x)


def market_day(at, symbol: str) -> pd.Timestamp:
    """The market's own date at that moment. A plain date is taken as it is; a time without a zone is this computer's."""
    t = pd.Timestamp(at)
    if len(str(at)) > 10:
        t = t if t.tzinfo else pd.Timestamp(t.to_pydatetime().astimezone())
        t = t.tz_convert(TIMEZONES[market_of(symbol)]).tz_localize(None)
    return t.normalize()


def _nearer(value: float, reference: float, factor: float) -> bool:
    """Is `value` in old-share units, i.e. closer to reference x factor than to reference?"""
    x = math.log(value / reference)
    return abs(x - math.log(factor)) < abs(x)


def find_splits(trades: pd.DataFrame, prices: Callable, splits: Callable) -> dict[str, dict]:
    """{trade id: {"factor", "stopWas", "stopFactor", "stopAt", "check"}} for trades written in an old share count.

    `loggedAt` and `stopAt` say when a trade was written down and when its stop was last set, so it is known which
    share count each is in. Older trades have neither: then the price decides after a large split, and after a small
    one the numbers are taken as untouched. `check` asks the user to look at the stop, because that is not certain.
    `stopWas` and `stopAt` identify the stop that was converted; a later change of the stop cancels it.
    """
    out = {}
    if not len(trades):
        return out
    has = trades.columns
    for symbol, g in trades.groupby("symbol"):
        s = splits(symbol)
        if s is None or not len(s):
            continue
        days = pd.DatetimeIndex([pd.Timestamp(d.date()) for d in s.index])
        since = lambda d: float(s[days > d].prod())  # noqa: E731
        for t in g.itertuples():
            day = market_day(t.ts, symbol)
            factor = since(day)
            if factor <= 0 or factor == 1:
                continue
            small = max(factor, 1 / factor) <= SMALL
            logged = t.loggedAt if "loggedAt" in has else None
            first = days[days > day].min()
            check = False
            if not _given(logged) or (market_day(logged, symbol) >= first and market_day(logged, symbol) > day):
                close = prices(symbol)
                then = close[close.index <= day] if close is not None else ()
                if small:
                    check = True
                elif len(then) and not _nearer(t.price, float(then.iloc[-1]), factor):
                    continue

            stop_factor, stop_at = 1.0, t.stopAt if "stopAt" in has else None
            if _given(t.stop) and t.stop > 0:
                if _given(stop_at):
                    changed = market_day(stop_at, symbol)
                    stop_factor = since(changed)
                    if changed > day and (days == changed).any():   # before or after you knew of the split?
                        shown = t.stopSplit if "stopSplit" in has else None
                        check = not (_given(shown) and math.isclose(shown, factor))
                    elif changed > days[days > day].max():
                        check = False                               # you have looked at it since
                elif 0.7 <= t.stop / t.price < 1 or _nearer(t.stop, t.price / factor, factor):
                    stop_factor = factor
            out[str(t.id)] = {"factor": factor, "stopWas": float(t.stop) if stop_factor != 1 else None,
                              "stopFactor": stop_factor, "stopAt": str(stop_at) if _given(stop_at) else None,
                              "check": bool(check)}
    return out


def apply_splits(trades: pd.DataFrame, found: dict[str, dict]) -> pd.DataFrame:
    """Trades in today's share count. Their value and fees do not change."""
    if not found or not len(trades):
        return trades
    t = trades.copy()
    t["check"] = False
    for c in ("qty", "price", "stop", "target"):
        t[c] = pd.to_numeric(t[c]).astype(float)
    for i, trade_id in t["id"].astype(str).items():
        a = found.get(trade_id)
        if not a:
            continue
        t.loc[i, "qty"] = round(t.loc[i, "qty"] * a["factor"], 6)
        t.loc[i, ["price", "target"]] /= a["factor"]
        now = t.loc[i, "stopAt"] if "stopAt" in t else None
        if (str(now) if _given(now) else None) != a["stopAt"]:
            continue                                                # the stop was changed since the split was found
        t.loc[i, "check"] = a["check"]
        if a["stopWas"] is not None and t.loc[i, "stop"] == a["stopWas"]:
            t.loc[i, "stop"] /= a["stopFactor"]
    return t
