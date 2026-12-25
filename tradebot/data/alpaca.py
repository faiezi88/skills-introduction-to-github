"""US daily prices from Alpaca (free Basic plan), used to cross-check Yahoo.

Only market data is requested; nothing here can place an order.
Free plan: history from 2016, 200 requests a minute, no data from the latest 15 minutes.
A "paper only" account may be limited to the IEX exchange, whose prices are fine for a
check but whose volume is a small part of the market, so never screen on IEX volume.
"""

from __future__ import annotations

import time

import pandas as pd

from ..config import SETTINGS

URL = "https://data.alpaca.markets/v2/stocks/bars"
COLUMNS = {"o": "Open", "h": "High", "l": "Low", "c": "Close", "v": "Volume"}
MAX_LAST_DIFF = 0.01    # latest shared close may differ by 1%
MAX_DAY_DIFF = 0.03     # one day's move may differ by 3 points


class AlpacaError(Exception):
    pass


class AlpacaClient:
    def __init__(self, key: str, secret: str, get=None, sleep=time.sleep):
        import requests

        self._headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        self._get, self._sleep = get or requests.get, sleep
        self.feed = "sip"  # all US exchanges

    def _page(self, params: dict):
        for attempt in range(4):
            try:
                r = self._get(URL, params={**params, "feed": self.feed}, headers=self._headers, timeout=30)
            except OSError as e:  # requests' exceptions are OSErrors
                raise AlpacaError(f"cannot reach Alpaca ({type(e).__name__})") from None
            if r.status_code != 429:
                return r
            self._sleep(15 * (attempt + 1))
        raise AlpacaError("rate limit still reached after waiting")

    def bars(self, symbols: list[str], start: str, chunk: int = 100, adjustment: str = "all",
             asof: str | None = None) -> dict[str, pd.DataFrame]:
        """Daily bars, keyed by the Yahoo symbol (BRK-B, not BRK.B). Split- and dividend-adjusted by default.

        `asof` finds the company that used the symbol on that day, which matters for renamed and delisted stocks.
        """
        out: dict[str, pd.DataFrame] = {}
        for i in range(0, len(symbols), chunk):
            out.update(self._batch(symbols[i:i + chunk], start, adjustment, asof))
        return out

    def _batch(self, symbols: list[str], start: str, adjustment: str, asof: str | None) -> dict[str, pd.DataFrame]:
        names = {s.replace("-", "."): s for s in symbols}
        params = {"symbols": ",".join(names), "timeframe": "1Day", "adjustment": adjustment, "start": start,
                  "end": (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                  "limit": 10000}
        if asof:
            params["asof"] = asof
        raw: dict[str, list] = {}
        while True:
            r = self._page(params)
            if r.status_code == 403 and self.feed == "sip":
                self.feed = "iex"
                return self._batch(symbols, start, adjustment, asof)
            if r.status_code in (401, 403):
                raise AlpacaError("Alpaca rejected the API keys")
            if r.status_code == 400:  # one unknown symbol fails the whole request: split to isolate it
                if len(symbols) == 1:
                    return {}
                mid = len(symbols) // 2
                return {**self._batch(symbols[:mid], start, adjustment, asof),
                        **self._batch(symbols[mid:], start, adjustment, asof)}
            if r.status_code != 200:
                raise AlpacaError(f"Alpaca answered HTTP {r.status_code}")
            body = r.json()
            for s, rows in (body.get("bars") or {}).items():
                raw.setdefault(s, []).extend(rows)
            if not body.get("next_page_token"):
                break
            params["page_token"] = body["next_page_token"]
        return {names[s]: _frame(rows) for s, rows in raw.items() if rows and s in names}


def _frame(rows: list[dict]) -> pd.DataFrame:
    from .providers import drop_unfinished

    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["t"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    df.index.name = None
    return drop_unfinished(df[list(COLUMNS)].rename(columns=COLUMNS).astype(float).sort_index(), "US")


def compare(yahoo: pd.DataFrame, other: pd.DataFrame | None, days: int = 252) -> dict:
    """Do two sources agree over the last year? ok is None when there is too little to compare."""
    if other is None or other.empty:
        return {"ok": None, "last_diff": None, "bad_days": []}
    both = pd.concat([yahoo["Close"], other["Close"]], axis=1, keys=["a", "b"], join="inner").tail(days)
    if len(both) < 20:
        return {"ok": None, "last_diff": None, "bad_days": []}
    last = float(both["a"].iloc[-1] / both["b"].iloc[-1] - 1)
    moves = both.pct_change()
    gap = (moves["a"] - moves["b"]).abs()
    bad = list(gap.index[gap > MAX_DAY_DIFF])
    return {"ok": abs(last) <= MAX_LAST_DIFF and not bad, "last_diff": last, "bad_days": bad}


def describe(r: dict) -> str:
    if r["ok"] is None:
        return "not checked"
    if r["ok"]:
        return "ok"
    parts = [f"latest close {r['last_diff']:+.1%}"] if abs(r["last_diff"]) > MAX_LAST_DIFF else []
    if r["bad_days"]:
        parts.append(f"{len(r['bad_days'])} day(s) with a different move, last {r['bad_days'][-1].date()}")
    return "differs: " + ", ".join(parts)


def get_alpaca() -> AlpacaClient | None:
    if SETTINGS.demo or not (SETTINGS.alpaca_key and SETTINGS.alpaca_secret):
        return None
    return AlpacaClient(SETTINGS.alpaca_key, SETTINGS.alpaca_secret)
