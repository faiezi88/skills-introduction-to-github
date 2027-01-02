"""Stocks that look today like past big winners did before they doubled. A watchlist, never a buy signal.

From the study of every stock that doubled within a year (Bursa since 2000, US since 1988; the app's Winners page).
Each market's signs were chosen on its older prices only (Bursa 2002-2014, US 1989-2015) and then tested on 2016-2025
(US 2017-2025, with delisted stocks). The stocks such a list would have shown doubled more often (1.7 times on
Bursa, 3.3 times in the US, where much of it is only volatility), yet most of them did not double. `PAST` holds those rates, and the app shows them.

Bursa: close to the 52-week high, and a new high not long ago. US: far above the 52-week low. Ties go by RS rating.

This list changes no proposal, score, entry, stop or size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis.patterns import found
from .analysis.rs import rs_score
from .config import MARKETS
from .links import tradingview_url

SHOWN = 20
BARS = 253          # a year of closes and the day before it
FIFTH = 0.2
# Held-back years, each traded stock once a week: share that doubled / fell by half first within 252 sessions, in %.
# "same" is the rate of stocks that swing as much in the same year: part of the lead is only volatility.
PAST = {
    "bursa": {"years": "2016 to 2025", "win": 12.0, "win_all": 6.9, "win_same": 6.9, "lose": 12.3, "lose_all": 13.4, "good": "9 of 10"},
    "us": {"years": "2017 to 2025", "win": 15.5, "win_all": 4.7, "win_same": 11.4, "lose": 14.8, "lose_all": 7.9, "good": "7 of 9"},
}
# fact -> the best fifth is the "high" or the "low" one
SIGNS = {"bursa": {"near_high": "high", "since_high": "low"}, "us": {"above_low": "high"}}


def facts(df: pd.DataFrame) -> dict | None:
    """What the study measured, from closes up to the last finished day."""
    c = df["Close"].to_numpy(float)
    if len(c) < BARS or not np.isfinite(c[-BARS:]).all() or c[-BARS:].min() <= 0:
        return None
    year, last = c[-252:], c[-1]
    high = year.max()
    value = (df["Close"] * df["Volume"]).tail(50).mean()
    ma200 = c[-200:].mean()
    last50 = c[-50:]
    return {"close": float(last), "near_high": float(last / high), "above_low": float(last / year.min() - 1),
            "since_high": int(len(year) - 1 - np.flatnonzero(year >= high)[-1]),
            "value": float(value), "r6": float(last / c[-127] - 1), "r12": float(last / c[-253] - 1),
            "above200": bool(last > ma200), "range50": float(last50.max() / last50.min() - 1),
            "volatility": float(np.std(np.diff(c[-BARS:]) / c[-BARS:-1], ddof=1) * 252 ** .5),
            "strength": rs_score(df["Close"])}


def place(f: dict) -> str:
    """Where the price stands, in the same groups as the study."""
    if f["near_high"] < .5:
        return "Deep fall"
    if f["r6"] >= .5 and f["near_high"] >= .75:
        return "Strong run"
    if f["near_high"] >= .85 and f["range50"] <= .20:
        return "Quiet base near the high"
    if f["above200"]:
        return "Uptrend near the high, swinging widely" if f["near_high"] >= .85 else "Pullback inside an uptrend"
    return "Downtrend"


def rank(frames: dict[str, pd.DataFrame], market: str, as_of: str | None = None) -> pd.DataFrame:
    """Every traded stock with the signs it meets, best first. A sign is met by the best fifth of the traded stocks that day."""
    rules = MARKETS[market]
    rows = {}
    for s, df in frames.items():
        if as_of and len(df) and df.index[-1].date().isoformat() != as_of:
            continue            # no trade in the last session, or a late price
        f = facts(df)
        if f and f["close"] >= rules.min_price and f["value"] >= rules.min_avg_value:
            rows[s] = f
    t = pd.DataFrame.from_dict(rows, orient="index")
    if t.empty:
        return t
    t["rs"] = (t["strength"].rank(pct=True) * 99).round().clip(1, 99)
    met = {k: t[k].rank(pct=True).gt(1 - FIFTH) if side == "high" else t[k].rank(pct=True).le(FIFTH)
           for k, side in SIGNS[market].items()}
    t["met"] = [[k for k in met if met[k][s]] for s in t.index]
    t["signs"] = t["met"].str.len()
    return t.sort_values(["signs", "strength"], ascending=False)


def lookalikes(frames: dict[str, pd.DataFrame], market: str, names: dict, shariah: dict, sector_of, as_of: str,
               before: dict | None = None, bars: int = 120) -> dict:
    """The app's document for one market: the first tenth of the ranking, at most SHOWN of them, each with its chart."""
    t = rank(frames, market, as_of)
    tenth = int(np.ceil(len(t) / 10))
    old = {s["symbol"] for s in (before or {}).get("stocks", [])}
    stocks = []
    for s, f in t.head(min(SHOWN, tenth)).iterrows():
        df = frames[s]
        try:
            live = [n for n, p in found(df, market).items() if p["stage"] not in ("failed", "fell back")]
        except Exception:       # the pattern is an extra: a list without it is still right
            live = []
        stocks.append({"symbol": s, "name": names.get(s, s), "sector": sector_of(s), "shariah": shariah.get(s, "?"),
                       "close": f["close"], "rs": int(f["rs"]), "nearHigh": f["near_high"], "sinceHigh": int(f["since_high"]),
                       "aboveLow": f["above_low"], "met": f["met"], "r6": f["r6"], "r12": f["r12"],
                       "volatility": f["volatility"], "place": place(f), "pattern": live[0] if live else None,
                       "isNew": bool(old) and s not in old, "link": tradingview_url(s),
                       "chart": [float(f"{x:.4g}") for x in df["Close"].tail(bars)]})
    return {"asOf": as_of, "traded": len(t), "tenth": tenth, "stocks": stocks, "past": PAST.get(market)}
