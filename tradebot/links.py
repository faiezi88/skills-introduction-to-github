"""TradingView page of a symbol. Only a link: TradingView's terms forbid reading its pages by program.

TradingView names Bursa stocks by their short name (MYX:GCB, not 5102), so `data/universe/tradingview.csv` holds the
name of every stock in the universe, from Yahoo's price data. `python -m tradebot universe --links` rebuilds it.
"""

from __future__ import annotations

import csv
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from urllib.parse import quote

from .config import UNIVERSE_DIR

log = logging.getLogger(__name__)
FILE = UNIVERSE_DIR / "tradingview.csv"
PAGE = "https://www.tradingview.com/symbols/"
# Indices and Bitcoin, which are not in the file.
FIXED = {"^KLSE": "FTSEMYX:FBMKLCI", "^GSPC": "SPX", "^IXIC": "NASDAQ:IXIC", "BTC/MYR": "BTCUSD", "BTC-USD": "BTCUSD"}
EXCHANGES = {"NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NYQ": "NYSE", "ASE": "AMEX", "PCX": "AMEX", "BTS": "CBOE"}


@lru_cache(maxsize=1)
def _names() -> dict[str, str]:
    try:
        with open(FILE, newline="") as f:
            return {r["symbol"]: r["tradingview"] for r in csv.DictReader(f)}
    except Exception as e:      # a damaged file must not stop an alert
        log.warning("TradingView names not available: %s", type(e).__name__)
        return {}


def tradingview_url(symbol: str) -> str | None:
    """Address of the TradingView page of a Yahoo symbol, or None for a Bursa stock whose short name isn't known."""
    name = FIXED.get(symbol) or _names().get(symbol)
    if not name:
        if symbol.endswith(".KL") or symbol.startswith("^"):
            return None
        name = symbol.replace("-", ".")     # TradingView finds a US ticker without its exchange
    return PAGE + quote(name.replace(":", "-", 1), safe="") + "/"


def tradingview_name(symbol: str, meta: dict) -> str | None:
    """TradingView's name for a stock, from Yahoo's data about its price chart."""
    if symbol.endswith(".KL"):
        short = (meta.get("shortName") or "").strip()
        return f"MYX:{short}" if short and " " not in short else None
    exchange = EXCHANGES.get(meta.get("exchangeName"))
    return f"{exchange}:{symbol.replace('-', '.')}" if exchange else None


def update_links() -> int:
    """Look up every stock of the universe (about 2 minutes) and write the file. Names not found keep their old value."""
    from curl_cffi import requests

    session = requests.Session(impersonate="chrome")

    def look_up(symbol: str) -> str | None:
        for attempt in range(3):
            try:
                r = session.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                                params={"range": "1d", "interval": "1d"}, timeout=20)
                if r.status_code != 429:
                    return tradingview_name(symbol, r.json()["chart"]["result"][0]["meta"])
            except Exception as e:  # pragma: no cover - network
                log.debug("%s: %s", symbol, type(e).__name__)
            time.sleep(5 * (attempt + 1))
        return None

    symbols = []
    for market in ("bursa", "us"):
        with open(UNIVERSE_DIR / f"{market}.csv", newline="") as f:
            symbols += [r["symbol"] for r in csv.DictReader(f)]
    with ThreadPoolExecutor(4) as pool:
        found = dict(zip(symbols, pool.map(look_up, symbols)))
    old = _names()
    rows = [(s, found[s] or old.get(s)) for s in symbols if found[s] or old.get(s)]
    if sum(1 for v in found.values() if v) < len(symbols) / 2:
        raise RuntimeError("Yahoo answered for fewer than half of the stocks; the file was not changed")
    with open(FILE, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("symbol", "tradingview"), *rows])
    _names.cache_clear()
    return len(rows)
