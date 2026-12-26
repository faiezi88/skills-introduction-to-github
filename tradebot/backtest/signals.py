"""Replay the live screener day by day, using only what was known at each close.

The rolling checks (RS rating, Trend Template, liquidity) are computed for all days at once to find
candidates cheaply. Every candidate then goes through the live `build_proposal`, so the backtest
trades exactly what the bot would have proposed. Bursa fundamentals are left out: free sources only give
today's figures, and using them on past dates would leak the future. US earnings can be passed as `facts`,
because the SEC gives the date each number was filed.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..analysis.indicators import add_indicators
from ..analysis.market import assess_market
from ..config import MARKETS
from ..data.sec import earnings
from ..strategy.proposals import build_proposal

WINDOW = 504  # the live scan loads two years


def stock_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-day RS score, Trend Template checks 1-7 and liquidity for one stock.

    `Raw` is the price actually quoted that day (before later splits and dividends).
    """
    c, n = df["Close"], len(df)
    out = pd.DataFrame(index=df.index)
    pos = np.arange(n)
    arr = c.to_numpy()

    def roc(k):  # like rs.rs_score: a short history falls back to the first bar
        return arr / arr[np.maximum(pos - k, 0)] - 1

    out["rs_score"] = np.where(pos >= 129, 0.4 * roc(63) + 0.2 * roc(126) + 0.2 * roc(189) + 0.2 * roc(252), np.nan)
    m50, m150, m200 = (c.rolling(k).mean() for k in (50, 150, 200))
    hi = df["High"].rolling(252, min_periods=200).max()
    lo = df["Low"].rolling(252, min_periods=200).min()
    out["tt7"] = ((c > m150) & (c > m200) & (m150 > m200) & (m200 > m200.shift(22)) & (m50 > m150)
                  & (m50 > m200) & (c > m50) & (c >= 1.30 * lo) & (c >= 0.75 * hi) & (pos >= 219))
    out["value"] = (df["SplitClose"] * df["Volume"]).rolling(50, min_periods=1).mean()
    out["raw"] = df["Raw"]
    return out


def rs_table(features: dict[str, pd.DataFrame], members: pd.DataFrame | None = None) -> pd.DataFrame:
    """RS rating for every day and stock, ranked only against stocks that were on the list that day."""
    scores = pd.DataFrame({s: f["rs_score"] for s, f in features.items()})
    if members is not None:
        scores = scores.where(members.reindex(index=scores.index, columns=scores.columns, fill_value=False))
    return (scores.rank(axis=1, pct=True) * 99).round().clip(1, 99)


def market_statuses(index_df: pd.DataFrame, days: pd.DatetimeIndex) -> dict[pd.Timestamp, dict]:
    out = {}
    for d in days:
        out[d] = assess_market(index_df.loc[:d].tail(WINDOW), "index")
    return out


def as_filed(facts: pd.DataFrame, day: pd.Timestamp) -> dict:
    """The earnings the live scan would have had after the close of `day`, from reports filed before it."""
    e = earnings(facts, day)
    if e["a_eps"] is None and e["a_net"] is not None and len(e["a_net"]) >= 3:  # same fallback as sec.merge
        e["a_eps"] = e["a_net"]
    return e


def _stock_proposals(args) -> list[dict]:
    market, symbol, df, jobs, min_tt, facts = args
    filed = facts["filed"].sort_values().to_numpy() if facts is not None and len(facts) else None
    known: dict[int, dict] = {}  # earnings change only when something new has been filed
    rows = []
    # Averages once for the whole history. They look back at most 252 days, so a two-year window gives the same.
    df = add_indicators(df[["Open", "High", "Low", "Close", "Volume", "Raw"]])
    prices = ["Open", "High", "Low", "Close", "SMA50", "SMA150", "SMA200", "HIGH52", "LOW52"]
    for day, rs, status in jobs:
        i = df.index.get_loc(day)
        w = df.iloc[max(0, i + 1 - WINDOW): i + 1]
        k = w["Raw"].iloc[-1] / w["Close"].iloc[-1]  # to that day's quoted prices, so price steps are right
        q = w[prices] * k
        q["Volume"] = w["Volume"]
        fund = {}
        if filed is not None:
            n = int(np.searchsorted(filed, day.to_datetime64()))
            if n not in known:
                known[n] = as_filed(facts, day)
            fund = known[n]
        p = build_proposal(market, symbol, symbol, "?", q, rs, status, fund, min_tt)
        if p:
            rows.append({"day": day, "symbol": symbol, "status": status["status"], "score": p.score, "rs": rs,
                         "vcp": p.vcp, "entry": p.entry, "stop": p.stop, "target": p.target, "close": p.close,
                         "setup": (p.vcp or p.close >= p.entry * 0.95) and p.close <= p.entry * 1.05,
                         "action": p.action, "k": k})
    return rows


def _propose(market: str, hist: dict, rs: pd.DataFrame, statuses: dict, picks: pd.DataFrame,
             min_tt: int, workers: int, facts: dict) -> pd.DataFrame:
    """Run the live proposal maker for every True cell of `picks` (day x symbol)."""
    tasks = []
    for s in picks.columns[picks.any()]:
        jobs = [(d, float(rs.at[d, s]), statuses[d]) for d in picks.index[picks[s]]
                if statuses[d]["status"] and pd.notna(rs.at[d, s])]
        if jobs:
            tasks.append((market, s, hist[s], jobs, min_tt, facts.get(s)))
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_stock_proposals, tasks, chunksize=4))
    else:
        parts = [_stock_proposals(t) for t in tasks]
    return pd.DataFrame([r for p in parts for r in p])


def replay(market: str, hist: dict[str, pd.DataFrame], index_df: pd.DataFrame, start: str,
           end: str | None = None, random_per_day: int = 0, workers: int = 4,
           members: pd.DataFrame | None = None, facts: dict[str, pd.DataFrame] | None = None) -> dict:
    """Proposals for every day, plus (optionally) proposals for randomly picked liquid stocks.

    The random ones use the same entry, stop and target method without the stock selection, so the
    difference between the two shows what the selection rules add.
    `members` (day x symbol) says which stocks were on the list each day; without it, all of them always were.
    `facts` holds each stock's SEC numbers with filing dates (see data.sec.rows).
    """
    spec = MARKETS[market]
    feats = {s: stock_features(df) for s, df in hist.items() if len(df) >= 130}
    rs = rs_table(feats, members)

    def table(fn):
        return pd.DataFrame({s: fn(f) for s, f in feats.items()}).reindex(rs.index).fillna(False).astype(bool)

    liquid = table(lambda f: (f["raw"] >= spec.min_price) & (f["value"] >= spec.min_avg_value))
    tt7 = table(lambda f: f["tt7"])
    days = rs.loc[start:end].index.intersection(index_df.index)
    statuses = market_statuses(index_df, days)
    picks = (tt7 & liquid & (rs >= 70)).loc[days]
    out = {"proposals": _propose(market, hist, rs, statuses, picks, 8, workers, facts or {}),
           "liquid": liquid.loc[days], "statuses": statuses, "days": days}
    if random_per_day:
        pool = (liquid & rs.notna()).loc[days]
        order = pd.DataFrame(np.random.default_rng(0).random(pool.shape), index=pool.index, columns=pool.columns)
        chosen = order.where(pool).rank(axis=1) <= random_per_day
        out["random"] = _propose(market, hist, rs, statuses, chosen, 0, workers, {})
    return out
