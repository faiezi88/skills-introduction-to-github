"""Central configuration. Values can be overridden with environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
UNIVERSE_DIR = DATA_DIR / "universe"
CACHE_DIR = Path(os.getenv("TRADEBOT_CACHE_DIR", ROOT / ".cache"))
DB_PATH = Path(os.getenv("TRADEBOT_DB", ROOT / "tradebot.db"))


def _f(name: str, default: float) -> float:
    v = os.getenv(name, "").split("#")[0].strip()
    return float(v) if v else default


@dataclass(frozen=True)
class MarketSpec:
    key: str
    name: str
    currency: str
    index_symbol: str          # benchmark for market direction (O'Neil "M")
    extra_indices: tuple = ()
    lot_size: int = 1
    min_price: float = 0.0
    min_avg_value: float = 0.0  # 50-day average daily traded value (price * volume)
    fee_pct: float = 0.0        # Bitcoin only; shares use trading/fees.py
    buy_warning: str = ""       # shown with every buy setup in this market


TIMEZONES = {"bursa": "Asia/Kuala_Lumpur", "us": "America/New_York", "crypto": "Asia/Kuala_Lumpur"}

MARKETS: dict[str, MarketSpec] = {
    "bursa": MarketSpec(
        key="bursa", name="Bursa Malaysia", currency="MYR",
        index_symbol="^KLSE", lot_size=100,
        min_price=0.30, min_avg_value=1_000_000,
    ),
    "us": MarketSpec(
        key="us", name="US Stocks", currency="USD",
        index_symbol="^GSPC", extra_indices=("^IXIC",), lot_size=1,
        min_price=10.0, min_avg_value=10_000_000,
        buy_warning="BACKTEST WARNING: these rules lost about 1.5% a year in 2017-2026, while an S&P 500 ETF gained 13.8% a year",
    ),
    "crypto": MarketSpec(
        key="crypto", name="Bitcoin", currency="MYR",
        index_symbol="BTC/MYR", lot_size=1, fee_pct=0.006,
    ),
}

# "World situation" indicators (all free via Yahoo).
WORLD_INDICATORS = {
    "^VIX": "VIX (US fear index)",
    "^TNX": "US 10Y yield",
    "MYR=X": "USD/MYR",
    "BZ=F": "Brent oil",
    "DX-Y.NYB": "US Dollar index",
    "GC=F": "Gold",
}

# Free RSS headline feeds. Edit freely; broken feeds are skipped.
NEWS_FEEDS = {
    "CNBC Top News": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "Yahoo Finance": "https://finance.yahoo.com/news/rssindex",
    "The Star Business": "https://www.thestar.com.my/rss/Business/Business-News",
    "Malay Mail Money": "https://www.malaymail.com/feed/rss/money",
}


@dataclass
class Settings:
    capital: dict = field(default_factory=lambda: {
        "MYR": _f("TRADEBOT_CAPITAL_MYR", 10_000),
        "USD": _f("TRADEBOT_CAPITAL_USD", 5_000),
    })
    risk_per_trade: float = _f("TRADEBOT_RISK_PER_TRADE", 0.01)
    max_position_pct: float = _f("TRADEBOT_MAX_POSITION_PCT", 0.25)
    max_stop_pct: float = _f("TRADEBOT_MAX_STOP_PCT", 0.08)
    # A stock further than this above its 50-day average is labelled EXTENDED instead of BUY SETUP. 0 switches it off.
    max_above_ma50: float = _f("TRADEBOT_MAX_ABOVE_MA50", 0.25)
    # Portfolio limits, as shares of each currency account. 0 switches one off.
    max_open_risk: float = _f("TRADEBOT_MAX_OPEN_RISK", 0.06)
    max_sector_pct: float = _f("TRADEBOT_MAX_SECTOR_PCT", 0.25)
    pause_drawdown: float = _f("TRADEBOT_PAUSE_DRAWDOWN", 0.10)
    pause_days: float = _f("TRADEBOT_PAUSE_DAYS", 30)
    history_period: str = "2y"
    demo: bool = os.getenv("TRADEBOT_DEMO", "0").strip() == "1"
    crypto_exchange: str = os.getenv("TRADEBOT_CRYPTO_EXCHANGE", "luno")
    crypto_symbol: str = os.getenv("TRADEBOT_CRYPTO_SYMBOL", "BTC/MYR")
    alpaca_key: str = field(default=os.getenv("ALPACA_API_KEY_ID", "").strip(), repr=False)
    alpaca_secret: str = field(default=os.getenv("ALPACA_API_SECRET_KEY", "").strip(), repr=False)
    sec_contact: str = field(default=os.getenv("SEC_CONTACT", "").strip(), repr=False)


SETTINGS = Settings()
