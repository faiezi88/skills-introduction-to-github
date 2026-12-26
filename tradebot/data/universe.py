"""Stock universes: which symbols the screener scans."""

from __future__ import annotations

import logging
from functools import lru_cache

import pandas as pd

from ..config import UNIVERSE_DIR

log = logging.getLogger(__name__)
YAHOO_SECTORS = ("Basic Materials", "Communication Services", "Consumer Cyclical", "Consumer Defensive", "Energy",
                 "Financial Services", "Healthcare", "Industrials", "Real Estate", "Technology", "Utilities")


def load_universe(market: str) -> pd.DataFrame:
    """Return DataFrame[symbol, name, shariah]. shariah in {'yes','no','?'}."""
    full = UNIVERSE_DIR / f"{market}.csv"
    seed = UNIVERSE_DIR / f"{market}_seed.csv"
    path = full if full.exists() else seed
    df = pd.read_csv(path, dtype=str).fillna("")
    df["shariah"] = shariah_status(df) if market == "bursa" else "?"
    return df.drop_duplicates("symbol").reset_index(drop=True)


def shariah_status(df: pd.DataFrame) -> pd.Series:
    """On the SC list -> yes. Otherwise no, except trusts/REITs, which the SC lists separately -> '?'."""
    known = load_shariah()
    trust = df["name"].str.contains(r"reit|real estate|trust|stapled", case=False) | df["symbol"].str.contains("SS")
    default = trust.map({True: "?", False: "no" if known else "?"})
    return df["symbol"].map(known).fillna(default)


def load_shariah() -> dict[str, str]:
    p = UNIVERSE_DIR / "shariah_bursa.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str).fillna("")
    return dict(zip(df["symbol"].str.strip(), df["shariah"].str.strip().str.lower()))


@lru_cache(maxsize=1)
def load_sectors() -> dict[str, str]:
    p = UNIVERSE_DIR / "sectors.csv"
    if not p.exists():
        return {}
    df = pd.read_csv(p, dtype=str)
    return dict(zip(df["symbol"], df["sector"]))


def sector_of(symbol: str) -> str | None:
    if "/" in symbol or symbol.upper().startswith("BTC"):
        return "Bitcoin"
    return load_sectors().get(symbol.upper())


def update_sectors() -> pd.DataFrame:
    """Yahoo's sectors for Bursa and the official GICS sectors (from Wikipedia) for the S&P 1500."""
    import yfinance as yf
    from yfinance import EquityQuery

    rows = []
    for sector in YAHOO_SECTORS:
        q = EquityQuery("and", [EquityQuery("eq", ["exchange", "KLS"]), EquityQuery("eq", ["sector", sector])])
        offset = 0
        while True:
            quotes = yf.screen(q, offset=offset, size=250).get("quotes", [])
            rows += [(x["symbol"], sector, "Yahoo") for x in quotes]
            offset += len(quotes)
            if len(quotes) < 250:
                break
    if not rows:
        raise RuntimeError("Yahoo screener returned no sectors")
    for n in (500, 400, 600):
        tables = pd.read_html(f"https://en.wikipedia.org/wiki/List_of_S%26P_{n}_companies",
                              storage_options={"User-Agent": "Mozilla/5.0 tradebot"})
        t = next(t for t in tables if "GICS Sector" in t.columns)
        rows += [(s.replace(".", "-"), g, "GICS via Wikipedia") for s, g in zip(t["Symbol"].astype(str), t["GICS Sector"])]
    df = pd.DataFrame(rows, columns=["symbol", "sector", "source"]).drop_duplicates("symbol").sort_values("symbol")
    df.to_csv(UNIVERSE_DIR / "sectors.csv", index=False)
    load_sectors.cache_clear()
    return df


def update_bursa(max_symbols: int = 2000) -> pd.DataFrame:
    """Fetch every Bursa ordinary share from Yahoo's free screener (Main + ACE)."""
    import yfinance as yf
    from yfinance import EquityQuery

    q = EquityQuery("eq", ["exchange", "KLS"])
    rows, offset = [], 0
    while offset < max_symbols:
        res = yf.screen(q, offset=offset, size=250, sortField="intradaymarketcap", sortAsc=False)
        quotes = res.get("quotes", [])
        if not quotes:
            break
        rows += [{"symbol": x["symbol"], "name": x.get("longName") or x.get("shortName", "")} for x in quotes]
        offset += len(quotes)
        if len(quotes) < 250:
            break
    df = pd.DataFrame(rows).drop_duplicates("symbol")
    # Ordinary shares and stapled units only: no ETFs, rights, preference shares or LEAP (5-digit) stocks.
    df = df[df["symbol"].str.fullmatch(r"\d{4}(SS)?\.KL")]
    if df.empty:
        raise RuntimeError("Yahoo screener returned no Bursa stocks")
    df.to_csv(UNIVERSE_DIR / "bursa.csv", index=False)
    return df


def update_us() -> pd.DataFrame:
    """S&P 1500 = S&P 500 + MidCap 400 + SmallCap 600 (free lists from Wikipedia)."""
    pages = {
        "List_of_S%26P_500_companies": "Symbol",
        "List_of_S%26P_400_companies": "Symbol",
        "List_of_S%26P_600_companies": "Symbol",
    }
    frames = []
    for page, col in pages.items():
        try:
            tables = pd.read_html(f"https://en.wikipedia.org/wiki/{page}",
                                  storage_options={"User-Agent": "Mozilla/5.0 tradebot"})
            t = next(t for t in tables if col in t.columns)
            name_col = "Security" if "Security" in t.columns else t.columns[1]
            frames.append(pd.DataFrame({"symbol": t[col].astype(str).str.replace(".", "-", regex=False),
                                        "name": t[name_col]}))
        except Exception as e:  # pragma: no cover - network
            log.warning("could not load %s: %s", page, e)
    if not frames:
        raise RuntimeError("could not download any S&P list")
    df = pd.concat(frames).drop_duplicates("symbol")
    df.to_csv(UNIVERSE_DIR / "us.csv", index=False)
    return df
