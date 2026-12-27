"""What a US backtest needs: who was in the S&P 1500 on each past day, and prices that include delisted stocks.

Testing today's list on past prices would flatter the result, because today's members are the companies
that did well. data/universe/us_history.csv records the members at the start of every quarter instead.
"""

from __future__ import annotations

import logging
import re
import time

import pandas as pd

from ..config import UNIVERSE_DIR
from ..data.cache import cached

log = logging.getLogger(__name__)
HISTORY = UNIVERSE_DIR / "us_history.csv"
FIXES = UNIVERSE_DIR / "us_price_fixes.csv"
FIRST_DAY = "2016-01-01"  # Alpaca's free prices start here
FIRST_TEST_DAY = "2017-01-03"  # after a year of prices for the averages
MAX_AGE = 7 * 86_400
WIKI = "https://en.wikipedia.org/w/api.php"
TICKER = re.compile(r"\{\{\s*(?:nyse|nasdaq|bats|amex|cboe|nyse ?arca|nyse ?american|new york stock exchange)[ _]*"
                    r"(?:symbol|link)?\s*\|\s*(?:1=)?\s*([A-Za-z]{1,5}(?:[.\-/ ][A-Za-z])?)\s*[|}]", re.I)


def tickers(wikitext: str) -> set[str]:
    """Symbols in the largest table of a Wikipedia index list, spelled like Yahoo (BRK-B)."""
    best: list[str] = []
    for table in wikitext.split("\n{|"):
        rows = re.split(r"\n\|-", table.split("\n|}")[0])
        found = [re.sub(r"[./ ]", "-", m.group(1).upper()) for m in map(TICKER.search, rows) if m]
        best = max(best, found, key=len)
    return set(best)


def update_history(today: str | None = None) -> pd.DataFrame:
    """Rebuild us_history.csv from the versions of the three Wikipedia lists that were live each quarter."""
    import requests

    session = requests.Session()
    session.headers["User-Agent"] = "tradebot (historical index lists)"

    def ask(**params) -> dict:
        for _ in range(8):
            r = session.post(WIKI, data=params | {"action": "query", "prop": "revisions", "format": "json",
                                                  "formatversion": 2}, timeout=60)
            if r.status_code != 429:
                r.raise_for_status()
                return r.json()
            time.sleep(int(r.headers.get("retry-after", 10)))
        raise RuntimeError("Wikipedia kept asking to slow down")

    today = pd.Timestamp(today or pd.Timestamp.now().date())
    quarters = pd.date_range(FIRST_DAY, today, freq="QS").union([today])
    rows = []
    for n in (500, 400, 600):
        revs, more = [], {}
        while more is not None:
            j = ask(titles=f"List of S&P {n} companies", redirects=1, rvlimit=500, rvprop="ids|timestamp|size",
                    rvend="2015-01-01T00:00:00Z", **more)
            revs += j["query"]["pages"][0]["revisions"]
            more = j.get("continue")
        df = pd.DataFrame(revs)
        df["t"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        df = df.sort_values("t")
        df = df[df["size"] > 0.8 * df["size"].rolling(21, center=True, min_periods=1).median()]  # no vandalised pages
        picks = {q: int(df.loc[df["t"] <= q, "revid"].iloc[-1]) for q in quarters if (df["t"] <= q).any()}
        ids, text = sorted(set(picks.values())), {}
        for i in range(0, len(ids), 8):
            j = ask(revids="|".join(map(str, ids[i:i + 8])), rvprop="ids|content", rvslots="main")
            text |= {r["revid"]: r["slots"]["main"]["content"] for p in j["query"]["pages"] for r in p["revisions"]}
        for q, rev in picks.items():
            rows += [(q, s) for s in tickers(text[rev])]
    out = spans(pd.DataFrame(rows, columns=["day", "symbol"]).drop_duplicates(), quarters)
    out.to_csv(HISTORY, index=False)
    return out


def spans(rows: pd.DataFrame, quarters: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per unbroken stay on the list. `until` is the first list without the stock; empty means still on it."""
    out = []
    for s, g in rows.groupby("symbol"):
        on = quarters.isin(g["day"])
        for i in range(len(quarters)):
            if on[i] and (i == 0 or not on[i - 1]):
                j = next((k for k in range(i, len(quarters)) if not on[k]), None)
                out.append((s, quarters[i], quarters[j] if j is not None else pd.NaT))
    return pd.DataFrame(out, columns=["symbol", "since", "until"])


def load_history() -> pd.DataFrame:
    return pd.read_csv(HISTORY, parse_dates=["since", "until"], keep_default_na=False, na_values={"until": [""]})


def member_table(history: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """day x symbol: was the stock on the list? Each quarter's list is used from the day it was published."""
    out = pd.DataFrame(False, index=days, columns=sorted(history["symbol"].unique()))
    for r in history.itertuples():
        out.loc[(days >= r.since) & (pd.isna(r.until) | (days < r.until)), r.symbol] = True
    return out


def combine(adjusted: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Alpaca's adjusted and unadjusted bars -> the columns of backtest.data.prepare, without obvious bad ticks."""
    both = adjusted.index.intersection(raw.index)
    d, r = adjusted.loc[both].copy(), raw.loc[both]
    d["Raw"] = r["Close"]
    d["SplitClose"] = (r["Close"] * r["Volume"] / d["Volume"]).where(d["Volume"] > 0, d["Close"])
    d = d[(d[["Open", "High", "Low", "Close", "Raw"]] > 0).all(axis=1) & ~d.index.duplicated()]
    before, after = d["Close"].shift(), d["Close"].shift(-1)
    jump = pd.concat([d["Close"] / before, d["Close"] / after], axis=1)
    spike = ((jump > 1.25).all(axis=1) | (jump < 0.8).all(axis=1)) & ((before / after - 1).abs() < 0.05)
    d = d[~spike].copy()  # one close far from both neighbours, which agree with each other
    body = d[["Open", "Close"]]
    d["High"] = d["High"].where(d["High"] <= 1.6 * body.max(axis=1), body.max(axis=1))
    d["Low"] = d["Low"].where(d["Low"] >= 0.6 * body.min(axis=1), body.min(axis=1))
    return d


def close_gap(d: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Rescale earlier prices so that `day` opens at the previous close.

    Used for spin-offs and splits that Alpaca leaves out or adjusts the wrong way: the holder lost nothing.
    """
    i = d.index.searchsorted(day)
    if i == 0 or i >= len(d) or d.index[i] != day:
        return d
    d = d.copy()
    prices = [d.columns.get_loc(c) for c in ("Open", "High", "Low", "Close")]
    d.iloc[:i, prices] *= d["Open"].iloc[i] / d["Close"].iloc[i - 1]
    return d


def fix(hist: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Apply data/universe/us_price_fixes.csv."""
    hist = dict(hist)
    for r in pd.read_csv(FIXES, parse_dates=["day"], keep_default_na=False).itertuples():
        if r.symbol in hist:
            hist[r.symbol] = close_gap(hist[r.symbol], r.day)
    return hist


def load(history: pd.DataFrame, chunk: int = 50) -> dict[str, pd.DataFrame]:
    from ..data.alpaca import get_alpaca

    client = get_alpaca()
    if client is None:
        raise SystemExit("The US backtest needs Alpaca: put ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY in .env")
    until = history.groupby("symbol")["until"].agg(lambda u: pd.NaT if u.isna().any() else u.max())
    # Look a renamed or delisted symbol up on a day it was still in use: 92 days before the first list without it.
    asof = {s: None if pd.isna(u) else str((u - pd.Timedelta(days=92)).date()) for s, u in until.items()}
    out: dict[str, pd.DataFrame] = {}
    for when in sorted(set(asof.values()), key=str):
        names = [s for s in asof if asof[s] == when]
        for i in range(0, len(names), chunk):
            part = names[i:i + chunk]

            def fetch(part=part, when=when):
                adj, raw = (client.bars(part, FIRST_DAY, chunk, a, when) for a in ("all", "raw"))
                if client.feed != "sip":
                    raise SystemExit("this Alpaca account only gives IEX prices, whose volume is too small to screen on")
                return {s: combine(adj[s], raw[s]) for s in adj if s in raw}

            out |= cached(f"us-backtest:{when}:{','.join(part)}", MAX_AGE, fetch) or {}
        log.info("%d histories", len(out))
    return fix({s: d for s, d in out.items() if len(d)})
