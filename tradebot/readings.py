"""Did the chart readings help? Scores what the daily run logged, against the other stocks listed the same day.

  python -m tradebot readings --state STATE_DIR

Each case is bought at the next open and measured 20 sessions later, minus the average of the other stocks on that
day's list. Costs are left out. Only the day a breakout or candle was confirmed counts, so one signal is one case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSIONS = 20
ENOUGH, MONTHS = 200, 12     # set before any result was in: with fewer cases or months, luck looks like skill


def _signals(mark: dict) -> list[str]:
    out = list(mark.get("candles", []))
    if mark.get("new") and mark.get("stage") == "confirmed":
        out += [f"{mark['pattern']}, confirmed breakout", "Any confirmed breakout"]
    return out


def _piece(hist: dict[str, pd.DataFrame], symbol: str, day: pd.Timestamp) -> pd.DataFrame | None:
    """The part of a stock's history that holds `day`: split_at_errors cuts it where Yahoo missed a split."""
    parts = [hist.get(symbol)] + [d for s, d in hist.items() if s.startswith(f"{symbol}#")]
    return next((d for d in parts if d is not None and day in d.index), None)


def margin(cases: pd.DataFrame) -> float:
    """95% margin of the average gain. Cases of one month move together, so months are what is counted."""
    months = cases["month"].nunique()
    if months < 3:
        return np.nan
    df = months - 1
    t = 1.96 + 2.4 / df + 3 / df ** 2             # Student's t, close enough from 3 months up
    sums = (cases["gain"] - cases["gain"].mean()).groupby(cases["month"]).sum()
    return t * float(np.sqrt((sums ** 2).sum() * months / df)) / len(cases)


def _later_gain(df: pd.DataFrame | None, day: pd.Timestamp) -> float:
    if df is None or day not in df.index:
        return np.nan
    i = df.index.get_loc(day)
    return float(df["Close"].iloc[i + SESSIONS] / df["Open"].iloc[i + 1] - 1) if i + SESSIONS < len(df) else np.nan


def score(days: list[dict], hist: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per signal: cases, average gain over the day's list, and its 95% margin (grouped by month)."""
    cases = []
    for d in days:
        day = pd.Timestamp(d["date"])
        gains = {s: _later_gain(_piece(hist, s, day), day) for s in d.get("readings") or {}}
        gains = {s: g for s, g in gains.items() if np.isfinite(g)}
        if len(gains) < 2:
            continue
        total = sum(gains.values())
        for s, g in gains.items():
            others = (total - g) / (len(gains) - 1)
            cases += [{"signal": k, "month": day.to_period("M"), "gain": g - others} for k in _signals(d["readings"][s])]
    rows = []
    for name, c in pd.DataFrame(cases, columns=["signal", "month", "gain"]).groupby("signal"):
        rows.append({"signal": name, "n": len(c), "months": c["month"].nunique(), "gain": float(c["gain"].mean()),
                     "margin": margin(c)})
    return pd.DataFrame(rows, columns=["signal", "n", "months", "gain", "margin"]).sort_values("n", ascending=False)


def verdict(n: int, months: int, gain: float, margin: float) -> str:
    if n < ENOUGH or months < MONTHS:
        return f"too early, {n} of {ENOUGH} cases and {months} of {MONTHS} months"
    return "no clear difference" if abs(gain) <= margin else "better" if gain > 0 else "worse"


def report(days: list[dict], hist: dict[str, pd.DataFrame]) -> str:
    t = score(days, hist)
    if t.empty:
        return f"No reading is {SESSIONS} sessions old yet, so there is nothing to score."
    lines = [f"{SESSIONS} sessions after the signal, against the other listed stocks of the same day, before costs:"]
    for r in t.itertuples():
        pm = f" ± {r.margin:.1%}" if np.isfinite(r.margin) else ""
        lines.append(f"  {r.signal}: {r.gain:+.1%}{pm} ({verdict(r.n, r.months, r.gain, r.margin)})")
    return "\n".join(lines)


def run(state: dict) -> str:
    """Report per market from the exported `days` collection."""
    from .backtest.data import load, split_at_errors
    from .config import MARKETS

    out = []
    for market in ("bursa", "us"):
        days = [d["data"] for d in state["days"].values() if d["data"].get("market") == market and d["data"].get("readings")]
        symbols = sorted({s for d in days for s in d["readings"]})
        hist = load(symbols, min(d["date"] for d in days), fresh=True) if days else {}
        if market == "bursa":      # its price limits reveal bad prices; the US has no such limits
            hist = split_at_errors(hist)
        out.append(f"{MARKETS[market].name}, {len(days)} days logged\n{report(days, hist)}")
    return "\n\n".join(out)
