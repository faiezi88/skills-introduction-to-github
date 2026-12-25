"""Long price histories for backtesting, with both adjusted and originally quoted prices."""

from __future__ import annotations

import logging

import pandas as pd

from ..data.cache import cached
from ..data.providers import _age_limit, drop_unfinished

log = logging.getLogger(__name__)
DAY = 86_400


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Yahoo's unadjusted-for-dividends download -> OHLCV adjusted for dividends and splits, plus
    SplitClose (adjusted for splits only, matching Volume) and Raw (the price quoted on the day)."""
    d = raw.dropna(subset=["Close", "Adj Close"])
    d = d[(d[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    if d.empty:
        return pd.DataFrame()
    d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    k = d["Adj Close"] / d["Close"]
    out = pd.DataFrame({c: d[c] * k for c in ("Open", "High", "Low", "Close")})
    out["High"] = out[["Open", "High", "Close"]].max(axis=1)
    out["Low"] = out[["Open", "Low", "Close"]].min(axis=1)
    out["Volume"] = d["Volume"].fillna(0).astype(float)
    out["SplitClose"] = d["Close"]
    s = d["Stock Splits"].replace(0, 1).fillna(1) if "Stock Splits" in d else pd.Series(1.0, index=d.index)
    later = s[::-1].cumprod()[::-1].shift(-1).fillna(1)  # splits after this day
    out["Raw"] = d["Close"] * later
    return out


def impossible_moves(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Days whose move Bursa's price limits rule out: a missing split at Yahoo or a bad tick.

    The limit is 30% a day from RM1 up and 30 sen below RM1. The margin allows for a changed reference price.
    Large moves in penny stocks are inside the 30 sen limit, so they are real and are kept.
    """
    before = (df["Raw"] * df["SplitClose"].shift() / df["SplitClose"])  # yesterday's price on today's share count
    move = (df["Raw"] - before).abs()
    return df.index[move > (0.45 * before).where(before >= 1, 0.45)]


def split_at_errors(hist: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Cut a history at each impossible move, so no average, signal or trade spans it.

    Later pieces are named like 5182.KL#2 and are treated as newly listed.
    """
    out = {}
    for s, df in hist.items():
        cuts = [0, *df.index.get_indexer(impossible_moves(df)), len(df)]
        for n, (a, b) in enumerate(zip(cuts, cuts[1:]), 1):
            if b > a:
                out[s if n == 1 else f"{s}#{n}"] = df.iloc[a:b]
    return out


def load(symbols: list[str], start: str, chunk: int = 60, fresh: bool = False) -> dict[str, pd.DataFrame]:
    """`fresh` reloads anything saved before the last market close; otherwise a week-old copy will do."""
    import yfinance as yf

    max_age = _age_limit(symbols[0]) if fresh and symbols else 7 * DAY
    out = {}
    for i in range(0, len(symbols), chunk):
        part = symbols[i:i + chunk]

        def fetch(part=part):
            raw = yf.download(part, start=start, group_by="ticker", auto_adjust=False, actions=True,
                              threads=4, progress=False)
            res = {}
            for s in part:
                if s in raw.columns.get_level_values(0):
                    df = prepare(raw[s])
                    if len(df):
                        res[s] = drop_unfinished(df, s)
            return res

        got = cached(f"backtest:{','.join(part)}:{start}", max_age, fetch) or {}
        log.info("%d/%d: %d histories", i + len(part), len(symbols), len(got))
        out.update(got)
    return out
