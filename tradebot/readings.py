"""Did the chart readings help? Scores what the daily run logged, against the other stocks listed the same day.

  python -m tradebot readings --state STATE_DIR

Each case is bought at the next open and measured 20 sessions later, minus the average of the other stocks on that
day's list. Costs are left out. Only the day a breakout or candle was confirmed counts, so one signal is one case.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSIONS = 20
ENOUGH = 200     # agreed with the owner before any result was in: fewer cases prove nothing


def _signals(mark: dict) -> list[str]:
    out = list(mark.get("candles", []))
    if mark.get("new") and mark.get("stage") == "confirmed":
        out += [f"{mark['pattern']}, confirmed breakout", "Any confirmed breakout"]
    return out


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
        gains = {s: _later_gain(hist.get(s), day) for s in d.get("readings") or {}}
        gains = {s: g for s, g in gains.items() if np.isfinite(g)}
        if len(gains) < 2:
            continue
        total = sum(gains.values())
        for s, g in gains.items():
            others = (total - g) / (len(gains) - 1)
            cases += [{"signal": k, "month": day.to_period("M"), "gain": g - others} for k in _signals(d["readings"][s])]
    rows = []
    for name, c in pd.DataFrame(cases, columns=["signal", "month", "gain"]).groupby("signal"):
        by_month = (c["gain"] - c["gain"].mean()).groupby(c["month"]).sum()
        margin = 1.96 * float(np.sqrt((by_month ** 2).sum())) / len(c) if len(by_month) > 2 else np.nan
        rows.append({"signal": name, "n": len(c), "gain": float(c["gain"].mean()), "margin": margin})
    return pd.DataFrame(rows, columns=["signal", "n", "gain", "margin"]).sort_values("n", ascending=False)


def verdict(n: int, gain: float, margin: float) -> str:
    if n < ENOUGH or not np.isfinite(margin):
        return f"too early, {n} of {ENOUGH} cases"
    return "no clear difference" if abs(gain) <= margin else "better" if gain > 0 else "worse"


def report(days: list[dict], hist: dict[str, pd.DataFrame]) -> str:
    t = score(days, hist)
    if t.empty:
        return f"No reading is {SESSIONS} sessions old yet, so there is nothing to score."
    lines = [f"{SESSIONS} sessions after the signal, against the other listed stocks of the same day, before costs:"]
    for r in t.itertuples():
        margin = f" ± {r.margin:.1%}" if np.isfinite(r.margin) else ""
        lines.append(f"  {r.signal}: {r.gain:+.1%}{margin} ({verdict(r.n, r.gain, r.margin)})")
    return "\n".join(lines)


def run(state: dict) -> str:
    """Report per market from the exported `days` collection."""
    from .backtest.data import load
    from .config import MARKETS

    out = []
    for market in ("bursa", "us"):
        days = [d["data"] for d in state["days"].values() if d["data"].get("market") == market and d["data"].get("readings")]
        symbols = sorted({s for d in days for s in d["readings"]})
        hist = load(symbols, min(d["date"] for d in days), fresh=True) if days else {}
        out.append(f"{MARKETS[market].name}, {len(days)} days logged\n{report(days, hist)}")
    return "\n\n".join(out)
