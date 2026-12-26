"""Free sentiment sources. Each one returns None when it can't be reached, so a missing
source is reported as "not checked" and is never mistaken for "nothing found".

* Alpaca news        US headlines per stock, with history
* ApeWisdom          Reddit mention counts, today and 24 hours ago (US stocks)
* Google News RSS    Bursa headlines per company, and exchange "unusual market activity" queries
* SEC RSS            US trading suspensions
* alternative.me     Bitcoin Fear & Greed index (credit the source wherever it is shown)

Reddit, StockTwits, TradingView and Bursa forum pages are not scraped: their rules forbid it.
"""

from __future__ import annotations

import logging
import os
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import quote_plus

from ..data.cache import cached

log = logging.getLogger(__name__)
UA = {"User-Agent": "Mozilla/5.0 tradebot"}
HOUR = 3600
# Words too common in Malaysian company names to identify one on their own.
GENERIC = {"berhad", "bhd", "group", "holdings", "holding", "corporation", "corp", "malaysia", "resources",
           "industries", "international", "global", "the", "and", "company", "limited", "plc", "inc"}


def _get(url: str, **kw):
    import requests

    if url.startswith("https://news.google.com"):
        time.sleep(1)   # it refuses bursts of requests
    r = requests.get(url, timeout=20, **{"headers": UA, **kw})
    r.raise_for_status()
    return r


def _safe(name: str, key: str, age: float, fn):
    try:
        return cached(f"sentiment:{key}", age, fn)
    except Exception as e:
        log.warning("%s not available: %s", name, e)
        return None


def _feed(url: str) -> list[dict]:
    import feedparser

    items = []
    for e in feedparser.parse(_get(url).content).entries:
        ts = e.get("published_parsed") or e.get("updated_parsed")
        if ts:
            items.append({"at": datetime(*ts[:6], tzinfo=timezone.utc).isoformat(), "title": e.get("title", "").strip(),
                          "link": e.get("link", ""), "source": (e.get("source") or {}).get("title", "")})
    return items


def alpaca_news(symbols: list[str], days: int = 28, max_pages: int = 12) -> dict[str, list[dict]] | None:
    """{symbol: headlines, newest first}. A symbol whose history was cut short by the page limit is
    left out rather than reported with too few headlines."""
    head = {"APCA-API-KEY-ID": os.getenv("ALPACA_API_KEY_ID", "x"),
            "APCA-API-SECRET-KEY": os.getenv("ALPACA_API_SECRET_KEY", "x")}
    start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00Z")

    def fetch(symbol):
        rows, token = [], None
        for _ in range(max_pages):
            params = {"symbols": symbol.replace("-", "."), "start": start, "limit": 50}
            if token:
                params["page_token"] = token
            d = _get("https://data.alpaca.markets/v1beta1/news", params=params, headers=head).json()
            # A round-up that tags many stocks says little about any one of them.
            rows += [{"at": n["created_at"], "title": n["headline"], "link": n.get("url", ""),
                      "source": n.get("source", "")} for n in d["news"] if len(n["symbols"]) <= 4]
            token = d.get("next_page_token")
            if not token:
                return rows
        return rows

    out = {s: _safe(f"Alpaca news {s}", f"alpaca:{s}:{days}", 6 * HOUR, lambda s=s: fetch(s)) for s in symbols}
    out = {s: v for s, v in out.items() if v is not None}
    return out or None


def reddit_mentions(pages: int = 3) -> dict[str, dict] | None:
    def fetch():
        out = {}
        for p in range(1, pages + 1):
            for r in _get(f"https://apewisdom.io/api/v1.0/filter/all-stocks/page/{p}").json()["results"]:
                out[r["ticker"]] = {"rank": int(r["rank"]), "mentions": int(r["mentions"]),
                                    "before": int(r["mentions_24h_ago"] or 0)}
        return out

    return _safe("Reddit mentions", "apewisdom", HOUR, fetch)


def short_name(name: str) -> str:
    """'PJBumi Berhad' -> 'PJBumi'; keeps generic words when dropping them would leave one plain word."""
    words = re.sub(r"\(.*?\)", " ", name).replace(".", " ").split()
    while len(words) > 1 and words[-1].lower() in {"berhad", "bhd"}:
        words.pop()
    core = list(words)
    while len(core) > 2 and core[-1].lower() in GENERIC:
        core.pop()
    return " ".join(core)


def mentions(title: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(short_name(name))}\b", title, re.I) is not None


def google_news(name: str, days: int = 28) -> list[dict] | None:
    q = quote_plus(f'"{short_name(name)}" (Bursa OR shares OR Bhd) when:{days}d')
    items = _safe(f"Google News {name}", f"gnews:{q}", 6 * HOUR,
                  lambda: _feed(f"https://news.google.com/rss/search?q={q}&hl=en-MY&gl=MY&ceid=MY:en"))
    return None if items is None else [i for i in items if mentions(i["title"], name)]


def search_news(query: str, days: int = 3) -> list[dict] | None:
    q = quote_plus(f"{query} when:{days}d")
    return _safe(f"Google News {query[:30]}", f"gnews:{q}", 6 * HOUR,
                 lambda: _feed(f"https://news.google.com/rss/search?q={q}&hl=en-MY&gl=MY&ceid=MY:en"))


def uma_headlines(days: int = 14) -> list[dict] | None:
    """Recent stories on Bursa's unusual market activity (UMA) queries."""
    q = quote_plus(f'Bursa "unusual market activity" OR UMA query when:{days}d')
    items = _safe("Bursa UMA stories", f"uma:{days}", 6 * HOUR,
                  lambda: _feed(f"https://news.google.com/rss/search?q={q}&hl=en-MY&gl=MY&ceid=MY:en"))
    return None if items is None else [i for i in items if re.search(r"\bUMA\b|unusual market", i["title"], re.I)]


def sec_suspensions() -> list[dict] | None:
    contact = os.getenv("SEC_CONTACT")
    if not contact:   # the SEC asks automated clients to say who they are
        return None
    return _safe("SEC suspensions", "sec-suspensions", 6 * HOUR,
                 lambda: _feed_sec(f"tradebot {contact}"))


def _feed_sec(agent: str) -> list[dict]:
    import feedparser

    d = feedparser.parse(_get("https://www.sec.gov/rss/litigation/suspensions.xml", headers={"User-Agent": agent}).content)
    return [{"title": e.get("title", ""), "link": e.get("link", "")} for e in d.entries]


def bursa_shares() -> dict[str, float] | None:
    """Shares in issue per Bursa stock, from Yahoo's free screener. Today's count only, no history."""
    def fetch():
        import yfinance as yf
        from yfinance import EquityQuery

        out, offset = {}, 0
        while True:
            quotes = yf.screen(EquityQuery("eq", ["exchange", "KLS"]), offset=offset, size=250,
                               sortField="intradaymarketcap", sortAsc=False)["quotes"]
            out |= {q["symbol"]: float(q["sharesOutstanding"]) for q in quotes if q.get("sharesOutstanding")}
            offset += 250
            if len(quotes) < 250:
                return out or None

    return _safe("Bursa share counts", "bursa-shares", 24 * HOUR, fetch)


def fear_greed() -> dict | None:
    def fetch():
        d = _get("https://api.alternative.me/fng/?limit=31").json()["data"]
        return {"value": int(d[0]["value"]), "label": d[0]["value_classification"],
                "week_ago": int(d[7]["value"]), "month_ago": int(d[-1]["value"])}

    return _safe("Bitcoin Fear & Greed", "fng", 3 * HOUR, fetch)
