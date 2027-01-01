"""Market data providers.

* YahooProvider   - Bursa (.KL), US stocks, indices, world indicators (free, ~15 min delay)
* CryptoProvider  - Bitcoin via ccxt (Luno by default, free public data, no key)
* DemoProvider    - deterministic synthetic data for offline demo / tests

All history frames use columns: Open, High, Low, Close, Volume (DatetimeIndex, ascending).
"""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd

from ..config import SETTINGS
from .cache import cached

log = logging.getLogger(__name__)
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def last_close(symbol: str, now: pd.Timestamp | None = None) -> pd.Timestamp:
    """When the most recent full session ended (plus Yahoo's delay). Holidays are treated as weekdays.
    Bitcoin trades every day, and its daily bar ends at midnight UTC (8am in Malaysia)."""
    if symbol.startswith("BTC-"):
        now = (now or pd.Timestamp.now(tz="UTC")).tz_convert("UTC")
        return now.normalize() - pd.Timedelta(seconds=1)
    bursa = symbol.endswith(".KL") or symbol == "^KLSE"
    tz, close = ("Asia/Kuala_Lumpur", "17:20") if bursa else ("America/New_York", "16:20")
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert(tz)
    t = pd.Timestamp(f"{now.date()} {close}", tz=tz)
    while t > now or t.weekday() >= 5:
        t = pd.Timestamp(f"{(t - pd.Timedelta(days=1)).date()} {close}", tz=tz)
    return t


def _age_limit(symbol: str) -> float:
    """Cached daily data is fresh only if it was saved after the last close."""
    return (pd.Timestamp.now(tz="UTC") - last_close(symbol)).total_seconds()


def drop_unfinished(df: pd.DataFrame, symbol: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Remove today's bar while the market is open: its partial volume fakes a 'dry-up'."""
    return df[df.index.normalize() <= pd.Timestamp(last_close(symbol, now).date())]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=OHLCV, index=pd.DatetimeIndex([]), dtype=float)
    df = df[[c for c in OHLCV if c in df.columns]].copy()
    df = df.dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None) if getattr(df.index, "tz", None) else pd.to_datetime(df.index)
    df["Volume"] = df["Volume"].fillna(0)
    return df.sort_index()


def split_events(raw: pd.DataFrame) -> list[dict]:
    s = raw["Stock Splits"].dropna() if "Stock Splits" in raw.columns else pd.Series(dtype=float)
    return [{"date": d.date().isoformat(), "ratio": float(r)} for d, r in s.items() if r > 0 and r != 1]


def _rows(get) -> tuple[pd.Series | None, pd.Series | None]:
    """(EPS, net income) from a Yahoo income statement, oldest first."""
    try:
        st = get()
    except Exception:
        return None, None

    def row(name):
        r = st.loc[name].dropna().sort_index().astype(float) if st is not None and name in st.index else None
        return r if r is not None and len(r) else None

    return row("Diluted EPS"), row("Net Income")


class YahooProvider:
    _info_blocked = False

    def history(self, symbol: str, period: str | None = None) -> pd.DataFrame:
        import yfinance as yf

        period = period or SETTINGS.history_period

        def fetch():
            return drop_unfinished(_clean(yf.Ticker(symbol).history(period=period, auto_adjust=True)), symbol)

        return cached(f"hist:{symbol}:{period}", _age_limit(symbol), fetch)

    def bulk_history(self, symbols: list[str], period: str | None = None,
                     chunk: int = 150) -> dict[str, pd.DataFrame]:
        """Download many symbols efficiently (one request per chunk)."""
        import yfinance as yf

        period = period or SETTINGS.history_period
        out: dict[str, pd.DataFrame] = {}
        for i in range(0, len(symbols), chunk):
            part = symbols[i:i + chunk]

            def fetch(part=part):
                raw = yf.download(part, period=period, group_by="ticker", auto_adjust=True,
                                  threads=True, progress=False)
                res = {}
                for s in part:
                    try:
                        sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
                        df = drop_unfinished(_clean(sub), s)
                        if not df.empty:
                            res[s] = df
                    except (KeyError, ValueError):
                        continue
                return res

            out.update(cached(f"bulk:{','.join(part)}:{period}", _age_limit(part[0]), fetch) or {})
        return out

    def splits(self, symbol: str) -> list[dict]:
        """Every share split and bonus issue Yahoo lists, as {"date", "ratio"}."""
        import yfinance as yf

        return cached(f"splits:{symbol}", _age_limit(symbol),
                      lambda: split_events(yf.Ticker(symbol).history(period="max", actions=True)))

    def close_on(self, symbol: str, day: str) -> float | None:
        """The close of that day or the last one before it, in today's shares but not lowered by later dividends."""
        import yfinance as yf

        end = pd.Timestamp(day) + pd.Timedelta(days=1)
        df = cached(f"close:{symbol}:{day}", _age_limit(symbol), lambda: yf.Ticker(symbol).history(
            start=end - pd.Timedelta(days=12), end=end, auto_adjust=False))
        return float(df["Close"].dropna().iloc[-1]) if len(df) else None

    def quote(self, symbol: str) -> float | None:
        import yfinance as yf

        df = cached(f"quote:{symbol}", 60 * 5, lambda: _clean(yf.Ticker(symbol).history(period="5d")))
        return float(df["Close"].iloc[-1]) if not df.empty else None

    def fundamentals(self, symbol: str) -> dict:
        """Data needed for CAN SLIM. Often incomplete for Bursa stocks."""
        import yfinance as yf

        def fetch():
            t = yf.Ticker(symbol)
            q_eps, q_net = _rows(lambda: t.quarterly_income_stmt)
            a_eps, a_net = _rows(lambda: t.income_stmt)
            info = {}
            if not YahooProvider._info_blocked:
                try:
                    info = t.info or {}
                except Exception:
                    pass
                # Yahoo often refuses profile data (HTTP 401/429); don't retry it for every stock.
                YahooProvider._info_blocked = not info.get("marketCap")
            if q_eps is None and q_net is None and not info:
                raise RuntimeError("no fundamentals returned")  # don't cache an empty answer
            return {
                "name": info.get("shortName") or info.get("longName"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "market_cap": info.get("marketCap"),
                "inst_pct": info.get("heldPercentInstitutions"),
                "float_shares": info.get("floatShares"),
                "roe": info.get("returnOnEquity"),
                "pe": info.get("trailingPE"),
                "div_yield": info.get("dividendYield"),
                "q_eps": q_eps,
                "q_net": q_net,
                "a_eps": a_eps if a_eps is not None and len(a_eps) >= 3 else a_net,
            }

        try:
            return cached(f"fund:{symbol}", 60 * 60 * 24, fetch)
        except Exception as e:  # pragma: no cover - network
            log.warning("fundamentals %s failed: %s", symbol, e)
            return {}


def in_ringgit(usd: pd.DataFrame, rate: pd.DataFrame) -> pd.DataFrame:
    """Convert dollar bars with each day's USD/MYR close (the last known one at weekends)."""
    if usd.empty or rate.empty:
        return usd.iloc[:0]
    k = rate["Close"].reindex(usd.index.union(rate.index)).ffill().reindex(usd.index)
    out = usd.copy()
    out[["Open", "High", "Low", "Close"]] = out[["Open", "High", "Low", "Close"]].mul(k, axis=0)
    return out[k.notna()]


class CryptoProvider:
    """Bitcoin via ccxt. Luno's daily bars need a key, so without one this falls back to Yahoo's
    BTC-USD, converted to ringgit when the pair is quoted in ringgit."""

    def __init__(self, exchange: str | None = None):
        self.exchange_id = exchange or SETTINGS.crypto_exchange

    @lru_cache(maxsize=1)
    def _ex(self):
        import ccxt

        return getattr(ccxt, self.exchange_id)({"enableRateLimit": True})

    def history(self, symbol: str | None = None, period: str | None = None) -> pd.DataFrame:
        symbol = symbol or SETTINGS.crypto_symbol

        def fetch():
            rows = self._ex().fetch_ohlcv(symbol, timeframe="1d", limit=500)
            df = pd.DataFrame(rows, columns=["ts"] + OHLCV)
            df.index = pd.to_datetime(df.pop("ts"), unit="ms")
            return _clean(df)

        try:
            return cached(f"crypto:{self.exchange_id}:{symbol}", 60 * 30, fetch)
        except Exception as e:
            log.warning("ccxt %s failed (%s); falling back to Yahoo BTC-USD", self.exchange_id, e)
            yahoo = YahooProvider()
            usd = yahoo.history("BTC-USD", period)
            return in_ringgit(usd, yahoo.history("MYR=X", period)) if symbol.endswith("/MYR") else usd

    def quote(self, symbol: str | None = None) -> float | None:
        symbol = symbol or SETTINGS.crypto_symbol
        try:
            return float(self._ex().fetch_ticker(symbol)["last"])
        except Exception:
            df = self.history(symbol)
            return float(df["Close"].iloc[-1]) if not df.empty else None


class DemoProvider:
    """Deterministic synthetic prices. Some symbols are built to show Stage-2 uptrends/VCPs."""

    def history(self, symbol: str, period: str | None = None) -> pd.DataFrame:
        return synthetic_history(symbol)

    def bulk_history(self, symbols, period=None, chunk=150):
        return {s: synthetic_history(s) for s in symbols}

    def splits(self, symbol: str) -> list[dict]:
        return []

    def close_on(self, symbol: str, day: str) -> float | None:
        return None

    def quote(self, symbol: str) -> float | None:
        return float(synthetic_history(symbol)["Close"].iloc[-1])

    def fundamentals(self, symbol: str) -> dict:
        rng = np.random.default_rng(_seed(symbol))
        q = pd.Series(np.cumprod(1 + rng.normal(0.08, 0.1, 8)), index=pd.date_range("2024-03-31", periods=8, freq="QE"))
        a = pd.Series(np.cumprod(1 + rng.normal(0.2, 0.1, 4)), index=pd.date_range("2022-12-31", periods=4, freq="YE"))
        return {"name": f"Demo {symbol}", "sector": "Demo", "inst_pct": float(rng.uniform(0.1, 0.8)),
                "q_eps": q, "a_eps": a, "market_cap": 1e9}


def _seed(symbol: str) -> int:
    import hashlib

    return int(hashlib.md5(symbol.encode()).hexdigest()[:8], 16)


def synthetic_history(symbol: str, n: int = 400) -> pd.DataFrame:
    seed = _seed(symbol)
    rng = np.random.default_rng(seed)
    kind = seed % 4  # 0,1 strong uptrend (some with VCP), 2 sideways, 3 downtrend
    drift = {0: 0.0015, 1: 0.0012, 2: 0.0, 3: -0.0012}[kind]
    rets = rng.normal(drift, 0.015, n)
    if kind in (0, 1):  # carve a VCP-like base in the last ~60 days: 3 contracting pullbacks
        base = n - 60
        pattern = [(-0.012, 8), (0.010, 8), (-0.007, 8), (0.006, 8), (-0.004, 8), (0.003, 8), (0.0005, 12)]
        i = base
        for mu, k in pattern:
            rets[i:i + k] = rng.normal(mu, 0.003, k)
            i += k
    close = 10 * np.exp(np.cumsum(rets))
    high = close * (1 + np.abs(rng.normal(0, 0.006, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.006, n)))
    open_ = np.r_[close[0], close[:-1]]
    vol = rng.integers(400_000, 1_200_000, n).astype(float)
    if kind in (0, 1):
        vol[-12:] *= 0.45  # volume dry-up at the right side of the base
    idx = pd.bdate_range(end=pd.Timestamp("2026-10-30"), periods=n)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def get_provider(market: str = "stock"):
    """market: 'crypto' -> CryptoProvider, anything else -> Yahoo (or Demo)."""
    if SETTINGS.demo:
        return DemoProvider()
    return CryptoProvider() if market == "crypto" else YahooProvider()
