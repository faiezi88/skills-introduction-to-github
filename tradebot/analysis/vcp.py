"""Volatility Contraction Pattern (Minervini) detector - a heuristic.

Looks at the last `lookback` bars, finds swing highs/lows with a zig-zag, measures each
pullback (swing high -> next swing low) and checks that:
  * there are at least 2 contractions,
  * each pullback is shallower than the previous one (tolerance allowed),
  * the final contraction is tight (<= max_last_pct),
  * volume is drying up (recent 10-day avg volume < 50-day avg),
  * price is near the pivot (the high of the last contraction).
The pivot is the suggested buy point; the low of the last contraction is a logical stop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def round_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Prices to 6 significant figures. Yahoo's 1.1099999 and 1.1100001 are both 1.11; unrounded, that noise
    decided which of two equal highs counted, or whether a swing was exactly 3%, and so moved the buy point."""
    df = df.copy()
    for col in df.columns.intersection(["Open", "High", "Low", "Close"]):
        p = df[col].to_numpy(float)
        known = np.isfinite(p) & (p > 0)
        scale = 10.0 ** (5 - np.floor(np.log10(p, where=known, out=np.zeros(len(p)))))
        df[col] = np.round(p * scale) / scale
    return df


def zigzag(high: pd.Series, low: pd.Series, threshold: float) -> list[tuple[int, float, str]]:
    """Return list of pivots (position, price, 'H'|'L'), alternating."""
    pivots: list[tuple[int, float, str]] = []
    high, low = high.tolist(), low.tolist()  # plain lists are much faster to walk
    trend = None
    ext_i, ext_p = 0, high[0]
    lo_i, lo_p = 0, low[0]
    for i in range(1, len(high)):
        h, l = high[i], low[i]
        if trend in (None, "up"):
            if h >= ext_p:
                ext_i, ext_p = i, h
            elif l <= ext_p * (1 - threshold):
                pivots.append((ext_i, ext_p, "H"))
                trend, lo_i, lo_p = "down", i, l
                continue
        if trend == "down":
            if l <= lo_p:
                lo_i, lo_p = i, l
            elif h >= lo_p * (1 + threshold):
                pivots.append((lo_i, lo_p, "L"))
                trend, ext_i, ext_p = "up", i, h
    # close out the last swing
    if trend == "down":
        pivots.append((lo_i, lo_p, "L"))
    elif trend == "up" and pivots:
        pivots.append((ext_i, ext_p, "H"))
    return pivots


def detect_vcp(df: pd.DataFrame, lookback: int = 90, threshold: float = 0.03,
               max_last_pct: float = 0.12, max_base_pct: float = 0.40,
               tolerance: float = 1.15, near_pivot_pct: float = 0.06) -> dict:
    out = {"is_vcp": False, "contractions": [], "pivot": None, "stop": None,
           "volume_dryup": False, "near_pivot": False, "base_depth": None}
    if len(df) < max(lookback, 60):
        return out
    d = round_prices(df.tail(lookback))
    piv = zigzag(d["High"], d["Low"], threshold)
    contractions = []
    for a, b in zip(piv, piv[1:]):
        if a[2] == "H" and b[2] == "L":
            contractions.append({"high": float(a[1]), "low": float(b[1]),
                                 "depth": float(1 - b[1] / a[1]),
                                 "high_date": d.index[a[0]], "low_date": d.index[b[0]]})
    # keep the contraction sequence starting at the base's highest high
    if contractions:
        start = max(range(len(contractions)), key=lambda k: contractions[k]["high"])
        contractions = contractions[start:]
    out["contractions"] = contractions
    if not contractions:
        return out

    last = contractions[-1]
    close = float(d["Close"].iloc[-1])
    # pivot: highest high since the last contraction's low began (right side of base)
    since = d.loc[last["high_date"]:]
    pivot = float(since["High"].max())
    vol10 = d["Volume"].tail(10).mean()
    vol50 = df["Volume"].tail(50).mean()
    depths = [c["depth"] for c in contractions]
    shrinking = all(later <= earlier * tolerance for earlier, later in zip(depths, depths[1:]))
    out.update({
        "pivot": pivot,
        "stop": float(last["low"]),
        "base_depth": float(1 - min(c["low"] for c in contractions) / contractions[0]["high"]),
        "volume_dryup": bool(vol50 > 0 and vol10 < vol50),
        "near_pivot": bool(close >= pivot * (1 - near_pivot_pct)),
    })
    out["is_vcp"] = bool(
        len(contractions) >= 2 and shrinking and depths[-1] <= max_last_pct
        and out["base_depth"] <= max_base_pct and out["volume_dryup"] and out["near_pivot"]
        and close <= pivot * 1.05  # not already extended far past the pivot
    )
    return out
