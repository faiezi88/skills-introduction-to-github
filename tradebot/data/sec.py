"""US company earnings from the SEC (free, official, no key).

Every number keeps the date it was filed, so `earnings(rows, as_of=...)` returns only what was
public on a past day. That is what a fair backtest of the "C" and "A" in CAN SLIM needs.

The SEC asks automated tools to name a contact in each request. Set SEC_CONTACT to an email
address you are happy to share with them; while it is empty, the SEC is never contacted.
"""

from __future__ import annotations

import logging
import threading
import time
from functools import lru_cache

import pandas as pd

from ..config import SETTINGS
from .cache import cached

log = logging.getLogger(__name__)
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{:010d}.json"
TAGS = {  # first tag with the newest data wins
    "eps": ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"),
    "net": ("NetIncomeLoss", "ProfitLoss"),
    "shares": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
}
FORMS = {"10-Q", "10-Q/A", "10-K", "10-K/A"}
SPANS = {"quarter": (75, 125), "nine_months": (245, 290), "year": (350, 380)}  # days; retailers have odd quarters
COLUMNS = ["metric", "span", "start", "end", "val", "filed", "accn"]


def rows(facts: dict) -> pd.DataFrame:
    """The few numbers we need from a (large) companyfacts document."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    out = []
    for metric, tags in TAGS.items():
        by_tag = [[f for unit in gaap.get(tag, {}).get("units", {}).values() for f in unit
                   if f.get("start") and f.get("form") in FORMS] for tag in tags]
        by_tag = sorted(filter(None, by_tag), key=lambda fs: max(f["end"] for f in fs), reverse=True)
        best = list(by_tag[0]) if by_tag else []
        if metric == "eps":  # companies switch tags; profit tags differ in meaning, so those are never mixed
            for older in by_tag[1:]:
                have = {(f["start"], f["end"]) for f in best}
                best += [f for f in older if (f["start"], f["end"]) not in have]
        for f in best:
            length = (pd.Timestamp(f["end"]) - pd.Timestamp(f["start"])).days
            span = next((k for k, (lo, hi) in SPANS.items() if lo <= length <= hi), None)
            if span:
                out.append((metric, span, f["start"], f["end"], float(f["val"]), f["filed"], f["accn"]))
    df = pd.DataFrame(out, columns=COLUMNS)
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


def _latest(df: pd.DataFrame, metric: str, span: str) -> pd.DataFrame:
    """Newest filed value per period, so restated (split-adjusted) numbers replace old ones."""
    d = df[(df["metric"] == metric) & (df["span"] == span)]
    return d.sort_values("filed").drop_duplicates("end", keep="last").set_index("end").sort_index()


def _with_q4(df: pd.DataFrame, metric: str) -> pd.Series:
    """Quarterly values. Companies don't report Q4 alone, so it is the year minus nine months."""
    q = _latest(df, metric, "quarter")
    year, nine, shares = _latest(df, "net", "year"), _latest(df, "net", "nine_months"), _latest(df, "shares", "year")
    vals, filed = q["val"].to_dict(), q["filed"].to_dict()
    for end, y in year.iterrows():
        part = nine[(nine["start"] - y["start"]).abs() <= pd.Timedelta(days=7)]
        if part.empty:
            continue
        v, when = y["val"] - part["val"].iloc[-1], y["filed"]
        if metric == "eps":
            if end not in shares.index or shares.at[end, "val"] <= 0:
                continue
            v, when = v / shares.at[end, "val"], max(when, shares.at[end, "filed"])
        if end not in vals or when > filed[end]:
            vals[end], filed[end] = v, when
    return pd.Series(vals, dtype=float).sort_index()


def _annual(df: pd.DataFrame) -> pd.Series | None:
    """Annual EPS as shown in one annual report (3 years), so a split can't fall between two years."""
    d = df[(df["metric"] == "eps") & (df["span"] == "year")].sort_values("filed")
    for accn in reversed(list(dict.fromkeys(d["accn"]))):
        s = d[d["accn"] == accn].drop_duplicates("end", keep="last").set_index("end")["val"].sort_index()
        if len(s) >= 3:
            return s
    return None


def earnings(df: pd.DataFrame, as_of=None) -> dict:
    """{q_eps, q_net, a_eps, a_net}, oldest first. as_of: only reports filed before that day."""
    if as_of is not None:
        df = df[df["filed"] < pd.Timestamp(as_of)]
    out = {"q_eps": _with_q4(df, "eps"), "q_net": _with_q4(df, "net"), "a_eps": _annual(df),
           "a_net": _latest(df, "net", "year")["val"]}
    for eps, net in (("q_eps", "q_net"), ("a_eps", "a_net")):  # some companies stopped reporting EPS in this format
        if out[eps] is not None and len(out[eps]) and len(out[net]):
            if (out[net].index[-1] - out[eps].index[-1]).days > 200:
                out[eps] = None
    return {k: (v if v is not None and len(v) else None) for k, v in out.items()}


def merge(yahoo: dict, official: dict | None) -> dict:
    """Use the SEC's numbers unless Yahoo already has a newer period (it shows results before the filing)."""
    out, used = dict(yahoo or {}), False
    for k in ("q_eps", "q_net", "a_eps"):
        new, old = (official or {}).get(k), out.get(k)
        if new is None:
            continue
        if old is None or not len(old) or new.index[-1] >= pd.Timestamp(old.index[-1]) - pd.Timedelta(days=10):
            out[k], used = new, True
    net = (official or {}).get("a_net")
    if out.get("a_eps") is None and net is not None and len(net) >= 3:  # total profit is the fallback, as with Yahoo
        out["a_eps"], used = net, True
    out["eps_source"] = "SEC" if used else "Yahoo"
    return out


class SecClient:
    def __init__(self, contact: str, get=None):
        import requests

        self.contact, self._get = contact.strip(), get or requests.get
        self._lock, self._next = threading.Lock(), 0.0

    def _json(self, url: str) -> dict | None:
        with self._lock:  # the SEC allows 10 requests a second; stay under it
            time.sleep(max(0.0, self._next - time.monotonic()))
            self._next = time.monotonic() + 0.15
        r = self._get(url, headers={"User-Agent": f"Tradebot personal research {self.contact}"}, timeout=30)
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            raise RuntimeError(f"SEC answered HTTP {r.status_code}")
        return r.json()

    def _cik(self, symbol: str) -> int | None:
        table = cached("sec:tickers", 7 * 86400, lambda: {
            v["ticker"].upper(): int(v["cik_str"]) for v in (self._json(TICKERS_URL) or {}).values()})
        return (table or {}).get(symbol.upper())

    def rows(self, symbol: str) -> pd.DataFrame | None:
        """All reported numbers for one US company, or None (no contact set, or not an SEC filer)."""
        if not self.contact:
            return None
        cik = self._cik(symbol)
        if cik is None:
            return None

        def fetch():
            facts = self._json(FACTS_URL.format(cik))
            return rows(facts) if facts else None

        return cached(f"sec:facts:{cik}", 86400, fetch)

    def earnings(self, symbol: str, as_of=None) -> dict | None:
        df = self.rows(symbol)
        return None if df is None or df.empty else earnings(df, as_of)


@lru_cache(maxsize=1)
def _client() -> SecClient:
    return SecClient(SETTINGS.sec_contact)


def add_official_earnings(symbol: str, fundamentals: dict) -> dict:
    """Fundamentals with SEC earnings where available. Any SEC problem leaves Yahoo's numbers in place."""
    if SETTINGS.demo or not SETTINGS.sec_contact:
        return fundamentals
    try:
        return merge(fundamentals, _client().earnings(symbol))
    except Exception as e:
        log.warning("SEC earnings %s failed: %s", symbol, e)
        return fundamentals
