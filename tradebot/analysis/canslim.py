"""William O'Neil's CAN SLIM - scored with whatever free data is available.

C  Current quarterly EPS up >= 25% vs same quarter last year
A  Annual EPS growth averages >= 25% (last 3 years) and the latest year grew
N  New high: price within 15% of 52-week high (new product/management can't be automated)
S  Supply/demand: up-day volume beats down-day volume (accumulation) over 50 days
L  Leader: RS rating >= 80
I  Institutional sponsorship: 10-80% owned by institutions
M  Market direction: confirmed uptrend (from market.assess_market)

Missing data -> None (not counted), so Bursa stocks are scored on fewer letters.
"""

from __future__ import annotations

import pandas as pd


def _growth(series: pd.Series | None, lag: int) -> float | None:
    if series is None or len(series) <= lag:
        return None
    prev, cur = float(series.iloc[-1 - lag]), float(series.iloc[-1])
    if prev <= 0:
        return None
    return cur / prev - 1


def _yoy(series: pd.Series | None) -> float | None:
    """Latest quarter vs the quarter one year earlier, matched by date so gaps can't shift it."""
    if series is None or not len(series):
        return None
    gap = abs((series.index[-1] - pd.to_datetime(series.index)).days - 365)
    k = int(gap.argmin())
    if gap[k] > 20 or series.iloc[k] <= 0:
        return None
    return float(series.iloc[-1] / series.iloc[k] - 1)


def canslim(df: pd.DataFrame, fundamentals: dict, rs_rating: float | None, market_status: str | None) -> dict:
    f = fundamentals or {}
    letters: dict[str, bool | None] = {}

    c = _yoy(f.get("q_eps"))
    if c is None:
        c = _yoy(f.get("q_net"))
    letters["C"] = None if c is None else c >= 0.25

    a_eps = f.get("a_eps")
    if a_eps is not None and len(a_eps) >= 3:
        gs = [g for g in (_growth(a_eps.iloc[: len(a_eps) - k], 1) for k in range(min(3, len(a_eps) - 1))) if g is not None]
        letters["A"] = (sum(gs) / len(gs) >= 0.25 and gs[0] > 0) if gs else None
    else:
        letters["A"] = None

    hi = df["High"].tail(252).max()
    letters["N"] = bool(df["Close"].iloc[-1] >= 0.85 * hi)

    tail = df.tail(50)
    chg = tail["Close"].diff()
    up_v, dn_v = tail.loc[chg > 0, "Volume"].sum(), tail.loc[chg < 0, "Volume"].sum()
    letters["S"] = bool(up_v > dn_v) if (up_v + dn_v) > 0 else None

    letters["L"] = None if rs_rating is None else rs_rating >= 80

    inst = f.get("inst_pct")
    letters["I"] = None if inst is None else 0.10 <= inst <= 0.80

    letters["M"] = None if market_status is None else market_status == "Confirmed Uptrend"

    known = [v for v in letters.values() if v is not None]
    return {
        "letters": letters,
        "score": sum(known),
        "known": len(known),
        "pct": (sum(known) / len(known)) if known else 0.0,
        "eps_q_growth": c,
    }
