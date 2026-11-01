"""Market direction (O'Neil's "M") and world-situation indicators.

Status:
  * Confirmed Uptrend - index above rising 50-day MA (or recent follow-through day)
                        and <= 4 distribution days in the last 25 sessions
  * Uptrend Under Pressure - 5+ distribution days, or index fell below the 50-day MA
                        while still above the 200-day MA
  * Correction        - index below 200-day MA or >= 10% off its high without a follow-through day
"""

from __future__ import annotations

import pandas as pd

from .indicators import sma

EXPOSURE = {
    "Confirmed Uptrend": (0.8, 1.0, "Can be fully invested in leading stocks."),
    "Uptrend Under Pressure": (0.3, 0.5, "Be selective, tighten stops, smaller positions."),
    "Correction": (0.0, 0.2, "Mostly cash. Watch-list building only."),
}


def distribution_days(df: pd.DataFrame, window: int = 25, decline: float = -0.002,
                      expire_rally: float = 0.05) -> list[pd.Timestamp]:
    """Close down >= 0.2% on higher volume than the day before. Expire after a 5% rally."""
    if df["Volume"].tail(window).sum() == 0:
        return []  # index has no volume data (e.g. some Yahoo indices)
    d = df.tail(window + 1)
    chg = d["Close"].pct_change()
    vol_up = d["Volume"] > d["Volume"].shift()
    days = d.index[(chg <= decline) & vol_up]
    last_close = d["Close"].iloc[-1]
    return [t for t in days if last_close < d.loc[t, "Close"] * (1 + expire_rally)]


def follow_through_day(df: pd.DataFrame, lookback: int = 60, min_gain: float = 0.0125) -> pd.Timestamp | None:
    """Most recent FTD: from a recent low, on day 4+ of the rally attempt, gain >= 1.25% on higher volume."""
    d = df.tail(lookback)
    if len(d) < 10:
        return None
    low_pos = int(d["Low"].values.argmin())
    low_level = d["Low"].iloc[low_pos]
    has_vol = d["Volume"].sum() > 0
    for i in range(low_pos + 3, len(d)):
        if d["Low"].iloc[low_pos + 1:i + 1].min() < low_level:
            return None  # rally attempt undercut the low
        gain = d["Close"].iloc[i] / d["Close"].iloc[i - 1] - 1
        vol_ok = (not has_vol) or d["Volume"].iloc[i] > d["Volume"].iloc[i - 1]
        if gain >= min_gain and vol_ok:
            return d.index[i]
    return None


def assess_market(df: pd.DataFrame, name: str = "") -> dict:
    if df is None or len(df) < 210:
        return {"name": name, "status": None, "note": "not enough index data"}
    c = df["Close"]
    m50, m200 = sma(c, 50), sma(c, 200)
    last, l50, l200 = c.iloc[-1], m50.iloc[-1], m200.iloc[-1]
    off_high = last / df["High"].tail(252).max() - 1
    dds = distribution_days(df)
    ftd = follow_through_day(df)
    recent_ftd = ftd is not None and (df.index[-1] - ftd).days <= 30
    rising50 = l50 > m50.iloc[-10]

    if last < l200 or (off_high <= -0.10 and not recent_ftd):
        status = "Correction"
    elif len(dds) >= 5 or last < l50:
        status = "Uptrend Under Pressure"
    elif (last > l50 and rising50) or recent_ftd:
        status = "Confirmed Uptrend"
    else:
        status = "Uptrend Under Pressure"

    lo, hi, advice = EXPOSURE[status]
    return {
        "name": name, "status": status, "close": float(last),
        "above_50": bool(last > l50), "above_200": bool(last > l200),
        "pct_off_high": float(off_high), "distribution_days": len(dds),
        "follow_through_day": ftd, "exposure": (lo, hi), "advice": advice,
        "chg_1m": float(c.iloc[-1] / c.iloc[-22] - 1),
    }


def world_view(series: dict[str, pd.DataFrame], labels: dict[str, str]) -> list[dict]:
    """Simple readable notes for macro indicators."""
    notes = []
    for sym, df in series.items():
        if df is None or len(df) < 25:
            continue
        c = df["Close"]
        last, chg = float(c.iloc[-1]), float(c.iloc[-1] / c.iloc[-22] - 1)
        note, risk = "", 0
        if sym == "^VIX":
            if last >= 30:
                note, risk = "Fear is high - expect big swings.", 2
            elif last >= 20:
                note, risk = "Elevated caution.", 1
            else:
                note = "Calm market."
        elif sym == "^TNX":
            note = "Yields rising fast - pressure on growth stocks." if chg > 0.08 else "Yields stable/falling."
            risk = 1 if chg > 0.08 else 0
        elif sym == "MYR=X":
            note = "Ringgit weakening - foreign outflow risk for Bursa." if chg > 0.02 else (
                "Ringgit strengthening - supportive for Bursa." if chg < -0.02 else "Ringgit stable.")
            risk = 1 if chg > 0.02 else 0
        elif sym == "BZ=F":
            note = "Oil up strongly - good for O&G, Petronas-linked stocks." if chg > 0.08 else (
                "Oil falling - weighs on O&G and government revenue." if chg < -0.08 else "Oil steady.")
        elif sym == "DX-Y.NYB":
            note = "Strong USD - headwind for emerging markets." if chg > 0.02 else "USD not a headwind."
            risk = 1 if chg > 0.02 else 0
        elif sym == "GC=F":
            note = "Gold surging - investors seeking safety." if chg > 0.06 else "Gold normal."
        notes.append({"symbol": sym, "label": labels.get(sym, sym), "last": last, "chg_1m": chg,
                      "note": note, "risk": risk})
    return notes
