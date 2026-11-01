"""Mark Minervini's Trend Template (Stage 2 uptrend filter) - 8 criteria.

1. Price above the 150-day and 200-day moving averages
2. 150-day MA above the 200-day MA
3. 200-day MA trending up for at least 1 month (~22 trading days)
4. 50-day MA above the 150-day and 200-day MAs
5. Price above the 50-day MA
6. Price at least 30% above its 52-week low
7. Price within 25% of its 52-week high
8. Relative Strength rating >= 70 (ideally 80-90+)
"""

from __future__ import annotations

import math

import pandas as pd

from .indicators import add_indicators

CRITERIA = [
    "Price > MA150 & MA200",
    "MA150 > MA200",
    "MA200 rising >= 1 month",
    "MA50 > MA150 & MA200",
    "Price > MA50",
    ">= 30% above 52w low",
    "Within 25% of 52w high",
    "RS rating >= 70",
]


def trend_template(df: pd.DataFrame, rs_rating: float | None = None, rs_min: float = 70) -> dict:
    if len(df) < 220:
        return {"passed": 0, "total": 8, "pass_all": False, "checks": {}, "reason": "not enough history"}
    d = add_indicators(df) if "SMA200" not in df.columns else df
    last = d.iloc[-1]
    c, m50, m150, m200 = last["Close"], last["SMA50"], last["SMA150"], last["SMA200"]
    m200_1m = d["SMA200"].iloc[-23]
    hi, lo = last["HIGH52"], last["LOW52"]
    if any(map(lambda x: x is None or (isinstance(x, float) and math.isnan(x)), [m50, m150, m200, m200_1m, hi, lo])):
        return {"passed": 0, "total": 8, "pass_all": False, "checks": {}, "reason": "indicators unavailable"}
    checks = {
        CRITERIA[0]: c > m150 and c > m200,
        CRITERIA[1]: m150 > m200,
        CRITERIA[2]: m200 > m200_1m,
        CRITERIA[3]: m50 > m150 and m50 > m200,
        CRITERIA[4]: c > m50,
        CRITERIA[5]: c >= 1.30 * lo,
        CRITERIA[6]: c >= 0.75 * hi,
        CRITERIA[7]: (rs_rating is not None and rs_rating >= rs_min),
    }
    passed = sum(bool(v) for v in checks.values())
    return {
        "passed": passed, "total": 8, "pass_all": passed == 8,
        "checks": {k: bool(v) for k, v in checks.items()},
        "pct_from_high": float(c / hi - 1), "pct_above_low": float(c / lo - 1),
    }
