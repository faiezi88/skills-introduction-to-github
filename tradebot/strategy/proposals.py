"""The proposal maker: market check -> screen -> rank -> sized trade proposals.

Nothing here places orders. It produces suggestions; you decide.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict, field

import pandas as pd

from ..analysis.canslim import canslim
from ..analysis.indicators import avg_daily_value, rsi
from ..analysis.market import assess_market, world_view
from ..analysis.rs import rs_ratings
from ..analysis.trend_template import trend_template
from ..analysis.vcp import detect_vcp, round_prices
from ..config import MARKETS, SETTINGS, WORLD_INDICATORS
from ..data.alpaca import compare, describe, get_alpaca
from ..data.providers import get_provider
from ..data.sec import add_official_earnings
from ..data.universe import load_universe

log = logging.getLogger(__name__)


@dataclass
class Proposal:
    market: str
    symbol: str
    name: str
    action: str            # BUY SETUP / WATCH / EXTENDED / AVOID
    styles: str            # "Swing (VCP)", "Position (CAN SLIM)", ...
    score: float
    close: float
    entry: float
    stop: float
    stop_pct: float
    target: float
    shares: int
    position_value: float
    risk_amount: float
    rs: float | None
    tt_passed: int
    vcp: bool
    contractions: str
    canslim: str
    shariah: str
    currency: str
    price_check: str = ""  # US: does Alpaca agree with Yahoo?
    reasons: list = field(default_factory=list)

    def as_row(self) -> dict:
        d = asdict(self)
        d["reasons"] = "; ".join(self.reasons)
        return d


# ----------------------------------------------------------------- market check
def market_overview(include_world: bool = True) -> dict:
    stock = get_provider("stock")
    out = {"markets": {}, "world": []}
    for key, spec in MARKETS.items():
        if key == "crypto":
            df = get_provider("crypto").history(SETTINGS.crypto_symbol)
        else:
            df = stock.history(spec.index_symbol)
        out["markets"][key] = assess_market(df, f"{spec.name} ({spec.index_symbol})")
        for extra in spec.extra_indices:
            out["markets"][f"{key}:{extra}"] = assess_market(stock.history(extra), extra)
    if include_world:
        series = {s: stock.history(s, period="6mo") for s in WORLD_INDICATORS}
        out["world"] = world_view(series, WORLD_INDICATORS)
    return out


# ----------------------------------------------------------------- sizing
def size_position(entry: float, stop: float, capital: float, lot: int, exposure: float,
                  risk_per_trade: float | None = None, max_position_pct: float | None = None) -> tuple[int, float]:
    """Shares so that (entry-stop)*shares ~= capital*risk%*exposure, capped by max position size."""
    rpt = SETTINGS.risk_per_trade if risk_per_trade is None else risk_per_trade
    mpp = SETTINGS.max_position_pct if max_position_pct is None else max_position_pct
    per_share = entry - stop
    if per_share <= 0 or entry <= 0:
        return 0, 0.0
    risk_budget = capital * rpt * exposure
    shares = min(risk_budget / per_share, capital * mpp / entry)
    shares = int(shares // lot * lot)
    return shares, shares * per_share


def round_tick(price: float, market: str, up: bool) -> float:
    """Round to a price you can actually order (Bursa bid sizes; 1 cent in the US)."""
    tick = 0.01
    if market == "bursa":
        tick = next(t for lim, t in ((1, 0.005), (10, 0.01), (100, 0.02), (float("inf"), 0.10)) if price < lim)
    n = round(price / tick, 6)
    return round((math.ceil(n) if up else math.floor(n)) * tick, 4)


# ----------------------------------------------------------------- screener
def too_far_above(close: float, ma50: float | None) -> str | None:
    """'31% above its 50-day average' when that is over the limit, so buying here would be chasing."""
    if not ma50 or not 0 < SETTINGS.max_above_ma50 < close / ma50 - 1:
        return None
    return f"{close / ma50 - 1:.0%} above its 50-day average"


def build_proposal(market: str, symbol: str, name: str, shariah: str, df: pd.DataFrame,
                   rs: float | None, market_status: dict | None, fundamentals: dict | None,
                   min_tt: int = 8) -> Proposal | None:
    spec = MARKETS[market]
    df = round_prices(df)
    tt = trend_template(df, rs)
    if tt["passed"] < min_tt:
        return None
    vcp = detect_vcp(df)
    status = (market_status or {}).get("status")
    cs = canslim(df, fundamentals or {}, rs, status)
    close = float(df["Close"].iloc[-1])
    reasons = [f"Trend Template {tt['passed']}/8"]

    if vcp["pivot"] and vcp["contractions"]:
        entry = vcp["pivot"] * 1.001
        structural_stop = vcp["stop"] * 0.995
        depths = "-".join(f"{c['depth'] * 100:.0f}" for c in vcp["contractions"])
    else:
        entry = float(df["High"].tail(20).max()) * 1.001
        structural_stop = float(df["Low"].tail(10).min()) * 0.995
        depths = ""
    stop = max(structural_stop, entry * (1 - SETTINGS.max_stop_pct))
    if stop >= entry:
        stop = entry * (1 - SETTINGS.max_stop_pct)
    entry = round_tick(entry, market, up=True)
    stop = round_tick(max(stop, entry * (1 - SETTINGS.max_stop_pct)), market, up=True)  # up: never exceed the max loss
    stop_pct = 1 - stop / entry

    styles = []
    if vcp["is_vcp"]:
        styles.append("Swing (VCP)")
        reasons.append(f"VCP {len(vcp['contractions'])}T ({depths}%), volume drying up")
    elif close >= entry * 0.95:
        styles.append("Swing (near pivot)")
    if rs is not None and rs >= 80 and cs["known"] >= 4 and cs["pct"] >= 0.7:
        styles.append("Position (CAN SLIM)")
        reasons.append(f"CAN SLIM {cs['score']}/{cs['known']}")
    if rs is not None:
        reasons.append(f"RS {rs:.0f}")
    if not styles:
        styles.append("Watchlist")

    extended = too_far_above(close, float(df["Close"].tail(50).mean()))
    exposure_hi = (market_status or {}).get("exposure", (1.0, 1.0))[1]
    if status == "Correction":
        action = "WATCH (market correction)"
    elif extended:
        action = "EXTENDED - don't chase"
        reasons.append(f"{extended} (limit {SETTINGS.max_above_ma50:.0%})")
    elif vcp["is_vcp"] or close >= entry * 0.95:
        action = "BUY SETUP"
        if spec.buy_warning:
            reasons.insert(0, spec.buy_warning)
    else:
        action = "WATCH"

    capital = SETTINGS.capital.get(spec.currency, 0)
    shares, risk_amt = size_position(entry, stop, capital, spec.lot_size, max(exposure_hi, 0.0))
    if status and status != "Confirmed Uptrend":
        reasons.append(f"size scaled to {exposure_hi:.0%} - market: {status}")
    if shares == 0:
        reasons.append(f"risk budget too small for 1 lot ({spec.lot_size} shares)")

    score = (tt["passed"] / 8 * 25 + (rs or 0) / 99 * 30 + (20 if vcp["is_vcp"] else 10 if close >= entry * 0.95 else 0)
             + cs["pct"] * 15 + (5 if vcp["volume_dryup"] else 0) + max(0, 5 + tt.get("pct_from_high", -1) * 20))
    letters = "".join(k if v else (k.lower() if v is False else "·") for k, v in cs["letters"].items())

    return Proposal(
        market=market, symbol=symbol, name=name, action=action, styles=", ".join(styles),
        score=round(score, 1), close=round(close, 4), entry=round(entry, 4), stop=round(stop, 4),
        stop_pct=round(stop_pct, 4), target=round_tick(entry * 1.20, market, up=False), shares=shares,
        position_value=round(shares * entry, 2), risk_amount=round(risk_amt, 2), rs=rs,
        tt_passed=tt["passed"], vcp=vcp["is_vcp"], contractions=depths, canslim=letters,
        shariah=shariah, currency=spec.currency, reasons=reasons,
    )


def check_prices(hist: dict[str, pd.DataFrame]) -> tuple[dict[str, str], str]:
    """Compare Yahoo's US prices with Alpaca's: ({symbol: verdict}, one-line summary). Never blocks a scan."""
    client = get_alpaca()
    if client is None and SETTINGS.demo:
        return {}, "synthetic demo data"
    if client is None:
        return {}, "Yahoo only (Alpaca not set up)"
    if not hist:
        return {}, "Yahoo (nothing to check with Alpaca)"
    start = (max(df.index[-1] for df in hist.values()) - pd.Timedelta(days=370)).date().isoformat()
    try:
        other = client.bars(list(hist), start)
    except Exception as e:
        log.warning("Alpaca check failed: %s", e)
        return {}, f"Yahoo only (Alpaca check failed: {e})"
    out = {s: describe(compare(df, other.get(s))) for s, df in hist.items()}
    n_ok, n_bad = (sum(v.startswith(k) for v in out.values()) for k in ("ok", "differs"))
    feed = "all exchanges" if client.feed == "sip" else "IEX exchange only"
    return out, (f"Yahoo, checked against Alpaca ({feed}): {n_ok} agree, {n_bad} differ, "
                 f"{len(out) - n_ok - n_bad} not checked")


def scan(market: str, min_tt: int = 8, max_fundamentals: int = 40,
         symbols: list[str] | None = None, progress=None) -> tuple[pd.DataFrame, dict]:
    """Run the full screen for 'bursa' or 'us'. Returns (proposals DataFrame, market status)."""
    spec = MARKETS[market]
    provider = get_provider("stock")
    uni = load_universe(market)
    if symbols:
        uni = uni[uni["symbol"].isin(symbols)]
    names = dict(zip(uni["symbol"], uni["name"]))
    shariah = dict(zip(uni["symbol"], uni["shariah"]))

    if progress:
        progress(0.05, f"Checking market direction ({spec.index_symbol})")
    m_status = assess_market(provider.history(spec.index_symbol), spec.name)

    if progress:
        progress(0.1, f"Downloading {len(uni)} price histories")
    hist = provider.bulk_history(list(uni["symbol"]))
    hist = {s: df for s, df in hist.items() if len(df) >= 130}
    if hist:  # drop suspended/delisted stocks that stopped trading
        newest = max(df.index[-1] for df in hist.values())
        hist = {s: df for s, df in hist.items() if (newest - df.index[-1]).days <= 7}
        # The close most stocks have. The source sometimes has a newer day for only a few of them.
        m_status["as_of"] = pd.Series([df.index[-1] for df in hist.values()]).mode().max().date().isoformat()
    rs = rs_ratings(hist)  # ranked against the WHOLE universe

    liquid = {s: df for s, df in hist.items()
              if df["Close"].iloc[-1] >= spec.min_price and avg_daily_value(df) >= spec.min_avg_value}
    if progress:
        progress(0.5, f"{len(liquid)}/{len(hist)} stocks pass liquidity; applying Trend Template")

    pre = [(s, df) for s, df in liquid.items() if trend_template(df, rs.get(s))["passed"] >= min_tt]
    pre.sort(key=lambda x: rs.get(x[0], 0), reverse=True)

    top = [s for s, _ in pre[:max_fundamentals]]
    with ThreadPoolExecutor(max_workers=4) as ex:
        get = (lambda s: add_official_earnings(s, provider.fundamentals(s))) if market == "us" else provider.fundamentals
        funds = dict(zip(top, ex.map(get, top)))

    checks, m_status["price_source"] = check_prices(dict(pre)) if market == "us" else ({}, "Yahoo")

    rows = []
    for i, (s, df) in enumerate(pre):
        fund = funds.get(s, {})
        if progress:
            progress(0.5 + 0.5 * (i + 1) / max(len(pre), 1), f"Analysing {s}")
        p = build_proposal(market, s, names.get(s) or (fund or {}).get("name") or s, shariah.get(s, "?"),
                           df, rs.get(s), m_status, fund, min_tt)
        if p:
            p.price_check = checks.get(s, "")
            if p.price_check.startswith("differs"):
                p.reasons.append(f"CHECK THE PRICE: Yahoo vs Alpaca {p.price_check}")
            rows.append(p.as_row())
    out = pd.DataFrame(rows)
    if not out.empty:
        order = {"BUY SETUP": 0, "WATCH": 1, "EXTENDED - don't chase": 1}
        out["_o"] = out["action"].map(order).fillna(2)
        out = out.sort_values(["_o", "score"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)
    m_status["universe"] = len(uni)
    m_status["with_history"] = len(hist)
    m_status["liquid"] = len(liquid)
    return out, m_status


# ----------------------------------------------------------------- bitcoin
def bitcoin_signal() -> dict:
    return bitcoin_signal_from(get_provider("crypto").history(SETTINGS.crypto_symbol))


def bitcoin_signal_from(df: pd.DataFrame | None) -> dict:
    if df is None or len(df) < 220:
        return {"signal": "NO DATA", "reasons": ["not enough BTC history"]}
    tt = trend_template(df, rs_rating=99)  # RS not meaningful for one asset
    m = assess_market(df, "BTC")
    vcp = detect_vcp(df, threshold=0.05, max_last_pct=0.15)
    r = float(rsi(df["Close"]).iloc[-1])
    close = float(df["Close"].iloc[-1])
    passed = tt["passed"] - 1  # exclude RS
    if passed >= 6 and m["status"] == "Confirmed Uptrend":
        signal = "BUY ZONE" if close <= df["High"].tail(20).max() * 1.03 and r < 75 else "UPTREND - wait for pullback"
    elif passed >= 4:
        signal = "NEUTRAL / HOLD"
    else:
        signal = "AVOID / CASH"
    entry = vcp["pivot"] or float(df["High"].tail(20).max())
    stop = max(vcp["stop"] or 0, entry * (1 - 0.10))
    return {
        "signal": signal, "close": close, "rsi": r, "trend_checks": passed, "status": m["status"],
        "entry": entry, "stop": stop, "vcp": vcp["is_vcp"],
        "reasons": [f"Trend criteria {passed}/7", f"BTC trend: {m['status']}", f"RSI {r:.0f}",
                    "VCP forming" if vcp["is_vcp"] else "no VCP"],
    }
