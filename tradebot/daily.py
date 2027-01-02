"""Daily update for the private tracker app.

Reads the trades and decisions exported from the app, scans one market, and writes JSON
documents for the app plus a manifest that says where each one goes. It never places an order.

  python -m tradebot daily bursa --state STATE_DIR --out OUT_DIR

STATE_DIR holds one file per app collection (trades.json, decisions.json, settings.json,
latest.json, stocks.json, days.json). Each is a list, or one object per line, of
{"id", "data", "version"}. Missing files mean "nothing stored yet".
"""

from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .analysis.indicators import sma
from .analysis.patterns import read_chart
from .analysis.rs import rs_ratings
from .analysis.trend_template import trend_template
from .analysis.vcp import detect_vcp
from .config import MARKETS, SETTINGS
from .data.providers import get_provider
from .data.universe import load_universe, sector_of
from .links import tradingview_url
from .strategy.proposals import bitcoin_signal, market_overview, scan, too_far_above
from .trading.limits import Limits, account_state, closes
from .trading.paper import positions_from
from .trading.risk import market_of
from .trading.splits import adjust_decision, adjust_trade, day_of, mark_late, merge
from .winners import lookalikes

log = logging.getLogger(__name__)

COLLECTIONS = ("trades", "decisions", "settings", "latest", "stocks", "days")
TOP_PROPOSALS = 40          # the app shows the best N; the full count is stored too
CHART_BARS = 90
SMALL_BARS = 60             # of the stocks beyond TOP_PROPOSALS, which get a chart reading only
CHARTS_PER_DOC = 120        # the app's database takes at most 256 KB a document, and a stock needs about 0.9 KB
PRICE_NOISE = 2e-6          # far smaller than any price step
BREAKOUT_VOLUME = 1.4       # O'Neil: volume at least 40% above average on a breakout
BTC = SETTINGS.crypto_symbol
HOME = "Asia/Kuala_Lumpur"  # trades are dated by the Malaysian day


# ---------------------------------------------------------------- state from the app
def doc_id(symbol: str) -> str:
    return symbol.replace("/", "-")


def load_state(folder: Path) -> dict[str, dict[str, dict]]:
    """{collection: {id: {"data":..., "version":...}}}. Fails loudly on a file it can't read,
    because treating it as empty would drop the user's positions from the update."""
    out: dict[str, dict[str, dict]] = {}
    for name in COLLECTIONS:
        p = Path(folder) / f"{name}.json"
        docs = {}
        if p.exists() and p.read_text().strip():
            text = p.read_text()
            try:
                rows = json.loads(text)
                if isinstance(rows, dict):
                    rows = rows["docs"] if "docs" in rows else [rows]
            except json.JSONDecodeError:
                rows = [json.loads(line) for line in text.splitlines() if line.strip()]
            for r in rows:
                docs[r["id"]] = {"data": r["data"], "version": r.get("version")}
        out[name] = docs
    return out


def stored_splits(state: dict) -> dict[str, list[dict]]:
    """Splits of the followed stocks, as the last daily run saved them."""
    return {d["data"]["symbol"]: d["data"]["splits"] for d in state["stocks"].values() if d["data"].get("splits")}


def new_splits(state: dict, symbols) -> dict[str, list[dict]]:
    """{symbol: its splits since your first trade or decision}. Keeps the saved ones if the source fails."""
    first: dict[str, str] = {}
    for d in [*state["trades"].values(), *state["decisions"].values()]:
        s = d["data"]["symbol"]
        day = day_of(d["data"])
        first[s] = min(first.get(s, day), day)
    known, out = stored_splits(state), {}
    for s in symbols:
        out[s] = known.get(s, [])
        try:
            out[s] = merge(out[s], [x for x in get_provider("stock").splits(s) if x["date"] > first[s]])
        except Exception as e:
            log.warning("splits of %s could not be read: %s", s, e)
    for i, d in state["trades"].items():
        if out.get(s := d["data"]["symbol"]):
            mark_late(d["data"], i, out[s], lambda day: _close_on(s, day))
    return out


def _close_on(symbol: str, day: str) -> float | None:
    try:
        return get_provider("stock").close_on(symbol, day)
    except Exception as e:
        log.warning("close of %s on %s could not be read: %s", symbol, day, e)
        return None


def trades_frame(state: dict, splits: dict | None = None) -> pd.DataFrame:
    """The journal's trades in time order, restated in today's shares if `splits` are given."""
    cols = ["id", "at", "symbol", "side", "qty", "price", "fees", "stop", "target", "mode", "day", "split"]
    rows = [{**{c: None for c in cols}, **adjust_trade({**d["data"], "id": i}, (splits or {}).get(d["data"]["symbol"]))}
            for i, d in state["trades"].items()]
    df = pd.DataFrame(rows, columns=cols)
    df["fees"] = pd.to_numeric(df["fees"]).fillna(0.0)
    df["market"] = [market_of(s) for s in df["symbol"]]
    df["currency"] = [MARKETS[m].currency for m in df["market"]]
    return df.sort_values(["at", "id"]).reset_index(drop=True)


def apply_settings(state: dict) -> None:
    s = state["settings"].get("main", {}).get("data", {})
    for cur, key in (("MYR", "capitalMYR"), ("USD", "capitalUSD")):
        if s.get(key):
            SETTINGS.capital[cur] = float(s[key])
    if s.get("riskPct"):
        SETTINGS.risk_per_trade = float(s["riskPct"]) / 100
    for name, key in (("max_open_risk", "openRiskPct"), ("max_sector_pct", "sectorPct"), ("pause_drawdown", "pausePct")):
        if s.get(key) is not None:   # 0 switches a limit off
            setattr(SETTINGS, name, float(s[key]) / 100)


# ---------------------------------------------------------------- chart readings: remarks, never a reason to trade
def reading(df: pd.DataFrame | None, market: str, index_close: pd.Series | None = None, held: bool = False) -> dict:
    """The chart reading for the app. Never blocks an update: these are only remarks."""
    try:
        return read_chart(df, market, index_close, held)
    except Exception as e:
        log.warning("chart reading failed: %s", e)
        return {"pattern": None, "candles": [], "warnings": [], "text": ["The chart could not be read today."]}


def logged(r: dict, as_of: str) -> dict:
    """What the day's record keeps of a reading, to be scored later by `tradebot.readings`."""
    out = {}
    if r["pattern"]:
        out = {k: r[k] for k in ("pattern", "stage", "pivot", "fail", "volume") if r[k] is not None}
        if r["confirmedOn"] == as_of:
            out["new"] = True
    candles = [c["name"] for c in r["candles"] if c.get("new")]
    return out | ({"candles": candles} if candles else {})


def chart_rows(props: list[dict], readings: dict, frames: dict) -> list[dict]:
    """The chart reading and a small chart of the stocks that pass the screen but are not among the listed best."""
    out = []
    for p in props:
        s, r = p["symbol"], readings[p["symbol"]]
        bars = frames[s].tail(SMALL_BARS)
        live = r["pattern"] and r.get("stage") != "failed"
        box = {"start": r["start"], "top": r["pivot"], "low": r["fail"]} if live else r.get("shape") or {}
        begin = next((i for i, d in enumerate(bars.index) if d.date().isoformat() >= box["start"]), None) if box.get("start") else None
        out.append({"symbol": s, "name": p["name"], "text": r["text"], "pattern": r["pattern"] if live else None,
                    "stage": r.get("stage"), "close": [float(f"{c:.5g}") for c in bars["Close"]], "from": begin,
                    "top": box.get("top"), "low": box.get("low"), "link": tradingview_url(s)})
    return out


# ---------------------------------------------------------------- one stock's situation
def _chart(df: pd.DataFrame) -> dict:
    bars = df.tail(CHART_BARS)
    return {"dates": [d.date().isoformat() for d in bars.index], "close": [float(x) for x in bars["Close"]]}


def at_or_below(price: float, level: float) -> bool:
    """Yahoo's prices carry noise in the 7th digit: a close of 0.39 can arrive as 0.3900001 and still hits a stop of 0.39."""
    return price <= level * (1 + PRICE_NOISE)


def at_or_above(price: float, level: float) -> bool:
    return price >= level * (1 - PRICE_NOISE)


def volume_ratio(df: pd.DataFrame) -> float | None:
    """The last day's volume against the average of the 50 days before it."""
    avg = float(df["Volume"].iloc[-51:-1].mean())
    return float(df["Volume"].iloc[-1]) / avg if avg else None


def broke_out(before: list[dict], frames: dict, skip: set[str]) -> list[dict]:
    """Buy setups of the previous session that closed above their buy point on strong volume,
    without being more than 5% past it or too far above the 50-day average. Best score first, leaving out stocks you already follow."""
    out = []
    for p in before:
        df, entry = frames.get(p["symbol"]), p.get("entry")
        if p.get("action") != "BUY SETUP" or p["symbol"] in skip or df is None or not entry or at_or_above(p["close"], entry):
            continue
        close, vol = float(df["Close"].iloc[-1]), volume_ratio(df)
        if too_far_above(close, float(df["Close"].tail(50).mean())):
            continue
        if at_or_above(close, entry) and at_or_below(close, entry * 1.05) and vol is not None and vol >= BREAKOUT_VOLUME:
            out.append({"symbol": p["symbol"], "name": p["name"], "entry": entry, "close": close, "volRatio": vol})
    return out


def assess_stock(df: pd.DataFrame, rs: float | None, held: dict | None, decision: dict | None,
                 crypto: bool = False) -> dict:
    """Latest numbers, a level (act / look / ok / info) and plain sentences on what changed."""
    c = df["Close"]
    close, prev = float(c.iloc[-1]), float(c.iloc[-2])
    ma50, ma200 = float(sma(c, 50).iloc[-1]), float(sma(c, 200).iloc[-1])
    prev50 = float(sma(c, 50).iloc[-2])
    vol_ratio = volume_ratio(df)
    tt = trend_template(df, 99 if crypto else rs)
    vcp = detect_vcp(df)
    notes: list[tuple[str, str, str]] = []  # (level, headline, sentence)

    if held:
        stop, avg = held.get("stop"), held["avg_cost"]
        gain = close / avg - 1
        if stop and at_or_below(close, stop):
            notes.append(("act", "Stop hit", f"Closed at {close:g}, at or below your stop of {stop:g}. The rule is to sell."))
        elif stop and close <= stop * 1.03:
            notes.append(("look", "Near stop", f"Only {close / stop - 1:.1%} above your stop of {stop:g}."))
        if not stop and gain <= -SETTINGS.max_stop_pct:
            notes.append(("act", "Big loss, no stop", f"Down {-gain:.0%} from your cost with no stop set. "
                          f"Your rules allow a loss of at most {SETTINGS.max_stop_pct:.0%}."))
        elif not stop:
            notes.append(("look", "No stop set", "Set a stop for this position before anything else."))
        if gain >= 0.20:
            notes.append(("look", "Up 20% or more", f"Up {gain:.0%} from your cost. O'Neil's rule is to consider taking some profit."))
        if close < ma50 and prev >= prev50:
            heavy = vol_ratio is not None and vol_ratio >= BREAKOUT_VOLUME
            notes.append(("act" if heavy else "look", "Fell below 50-day average",
                          "Closed below its 50-day average" + (" on heavy volume, a sell signal." if heavy else ".")))
    elif decision:
        entry, stop = decision.get("entry"), decision.get("stop")
        if entry:
            gap = close / entry - 1
            if gap > 0.05:
                notes.append(("info", "Extended", f"{gap:.0%} above the buy point of {entry:g}. Don't chase it."))
            elif not crypto and gap >= -0.03 and too_far_above(close, ma50):
                notes.append(("info", "Extended", f"{too_far_above(close, ma50)}. Don't chase it."))
            elif at_or_above(close, entry):
                strong = vol_ratio is not None and vol_ratio >= BREAKOUT_VOLUME
                notes.append(("act" if strong and decision["action"] == "watch" else "look", "Above buy point",
                              f"Closed above the buy point of {entry:g} on "
                              + (f"{vol_ratio:.1f}x normal volume." if vol_ratio else "unknown volume.")
                              + ("" if strong else " Volume does not confirm the breakout.")))
            elif gap >= -0.03:
                notes.append(("look", "Near buy point", f"{-gap:.1%} below the buy point of {entry:g}."))
            elif stop and at_or_below(close, stop):
                notes.append(("info", "Setup failed", f"Fell to {close:g}, below the planned stop of {stop:g}."))
    if not notes:
        if close > ma50 > ma200:
            notes.append(("ok", "Uptrend intact", "Above its 50-day and 200-day averages."))
        elif close < ma200:
            notes.append(("info", "Downtrend", "Below its 200-day average."))
        else:
            notes.append(("info", "Mixed trend", "Between its key averages or losing its uptrend."))
    order = {"act": 0, "look": 1, "ok": 2, "info": 3}
    notes.sort(key=lambda n: order[n[0]])
    return {
        "close": close, "prevClose": prev, "change": close / prev - 1,
        "asOf": df.index[-1].date().isoformat(),
        "ma50": ma50, "ma200": ma200, "volRatio": vol_ratio, "rs": None if crypto else rs,
        "trendPassed": tt["passed"] - (1 if crypto and tt["passed"] else 0), "trendTotal": 7 if crypto else 8,
        "pivot": vcp["pivot"], "vcp": vcp["is_vcp"],
        "level": notes[0][0], "headline": notes[0][1], "notes": [n[2] for n in notes],
        "chart": _chart(df),
    }


# ---------------------------------------------------------------- bitcoin
def luno_last() -> float | None:
    """Last BTC/MYR trade from Luno's public ticker (real time, no key)."""
    import requests

    if SETTINGS.demo:
        return None
    try:
        r = requests.get("https://api.luno.com/api/1/ticker", params={"pair": "XBTMYR"}, timeout=20)
        r.raise_for_status()
        return float(r.json()["last_trade"])
    except Exception as e:
        log.warning("Luno ticker failed: %s", e)
        return None


def btc_history() -> tuple[pd.DataFrame, str, str]:
    """(daily bars, currency, source). Luno's candles need a key, so the free daily bars are
    Yahoo's BTC-USD, scaled so the last close equals the current ringgit price."""
    if SETTINGS.demo:
        return get_provider("crypto").history(BTC), "MYR", "demo data"
    df = get_provider("stock").history("BTC-USD")
    if df.empty:
        return df, "MYR", "no Bitcoin price"
    last, source = luno_last(), "Luno price now; past days are Yahoo BTC-USD converted at today's rate"
    if last is None:   # never mix dollars into ringgit positions: convert, or show no price
        rate = get_provider("stock").history("MYR=X", period="6mo")
        if rate.empty:
            return df.iloc[:0], "MYR", "no Bitcoin price in ringgit"
        last, source = float(df["Close"].iloc[-1] * rate["Close"].iloc[-1]), "Yahoo BTC-USD converted to ringgit, delayed"
    k = last / float(df["Close"].iloc[-1])
    df = df.copy()
    df[["Open", "High", "Low", "Close"]] *= k
    return df, "MYR", source


# ---------------------------------------------------------------- the update
def _clean(x):
    """JSON-safe: no NaN, numpy scalars or timestamps."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float):
        return round(x, 6) if math.isfinite(x) else None
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.isoformat()
    return x


def tracked(state: dict, splits: dict | None = None) -> dict[str, dict]:
    """Every symbol you ever decided on or traded: {symbol: {"decision", "paper", "manual", "splits"}}.
    Levels are in today's shares; "splits" lists the ones since the open position or the decision."""
    splits = stored_splits(state) if splits is None else splits
    out: dict[str, dict] = {}
    for d in sorted((d["data"] for d in state["decisions"].values()), key=lambda d: d.get("at", "")):
        out.setdefault(d["symbol"], {})["decision"] = adjust_decision(d, splits.get(d["symbol"]))
    df = trades_frame(state, splits)
    for s in df["symbol"].unique():
        out.setdefault(s, {})
    for mode in ("paper", "manual"):
        pos = positions_from(df[df["mode"] == mode])
        for _, p in pos[pos["qty"] > 1e-9].iterrows():
            out[p["symbol"]][mode] = {k: (None if pd.isna(p[k]) else float(p[k])) for k in ("qty", "avg_cost", "stop", "target")}
    for s, t in out.items():
        days = [day_of(x) for x in df[(df["symbol"] == s) & (df["side"] == "buy")].to_dict("records")] \
            if t.get("paper") or t.get("manual") else [day_of(t["decision"])] if t.get("decision", {}).get("at") else []
        t["splits"] = [x for x in splits.get(s, []) if days and x["date"] > min(days)]
    return out


def _stock_docs(follow: dict, frames: dict, rs: dict, names: dict, now: str, source: str,
                currency: dict | None = None, splits: dict | None = None, as_of: str | None = None,
                index_close: pd.Series | None = None) -> dict[str, dict]:
    docs = {}
    for s, t in follow.items():
        base = {"symbol": s, "name": names.get(s, s), "market": market_of(s), "updatedAt": now, "source": source,
                "currency": (currency or {}).get(s, MARKETS[market_of(s)].currency)}
        if (splits or {}).get(s):
            base["splits"] = splits[s]
        held = t.get("manual") or t.get("paper")   # a real position matters more than a paper one when both are open
        df = frames.get(s)
        if df is None or len(df) < 60:
            docs[doc_id(s)] = {**base, "level": "look", "headline": "No price data",
                               "notes": ["The free price source returned nothing usable for this stock today."
                                         + (" Your stop was not checked." if held else "")]}
            continue
        doc = {**base, **assess_stock(df, rs.get(s), held, t.get("decision"), crypto=market_of(s) == "crypto")}
        if as_of and doc["asOf"] < as_of:
            doc["notes"].append(f"No price for {as_of} yet. These numbers are from {doc['asOf']}.")
        doc["notes"] += [f"Split or bonus issue on {x['date']}: 1 share became {x['ratio']:.4g}. The levels here are adjusted."
                         for x in t.get("splits", [])]
        doc["reading"] = reading(df, market_of(s), index_close, held=bool(held))
        docs[doc_id(s)] = doc
    return docs


def risk_doc(state: dict, prices, now: datetime, splits: dict | None = None) -> dict:
    """What the app can't work out by itself: each account's peak and pause, and the sectors of your stocks."""
    lim, trades = Limits.from_settings(), trades_frame(state, splits)
    trades["ts"] = [pd.Timestamp(t).tz_convert(HOME).tz_localize(None).isoformat() if pd.Timestamp(t).tzinfo
                    else t for t in trades["at"]]
    today = pd.Timestamp(now).tz_convert(HOME).tz_localize(None)
    accounts = {}
    for mode in ("paper", "manual"):
        accounts[mode] = {}
        for cur, capital in SETTINGS.capital.items():
            a = account_state(trades[trades["mode"] == mode], cur, capital, prices, lim, sector_of, today)
            accounts[mode][cur] = {"equity": a.equity, "peak": a.peak, "drawdown": a.drawdown,
                                   "pausedUntil": a.paused_until.date().isoformat() if a.paused_until is not None else None}
    followed = {s: sector_of(s) for s in tracked(state)}
    return {"updatedAt": now.isoformat(timespec="seconds"), "accounts": accounts,
            "sectors": {s: x for s, x in followed.items() if x},
            "limits": {"openRisk": lim.open_risk, "sector": lim.sector, "drawdown": lim.drawdown,
                       "pauseDays": lim.pause_days, "maxStop": SETTINGS.max_stop_pct}}


def build_update(market: str, state: dict, now: datetime | None = None) -> dict[str, dict]:
    """{document path: document} for one market's run."""
    from .news.headlines import fetch_headlines

    apply_settings(state)
    at = now or datetime.now(timezone.utc)
    now = at.isoformat(timespec="seconds")
    source = "Demo data, not real prices" if SETTINGS.demo else "Yahoo Finance daily closes (real, delayed)"
    splits = stored_splits(state)
    splits |= new_splits(state, [s for s in tracked(state) if market_of(s) != "crypto"])
    follow = tracked(state, splits)

    props, status = scan(market)
    as_of = status.get("as_of")
    if not as_of:
        raise RuntimeError(f"no {market} price histories came back; nothing written")
    uni = load_universe(market)
    names = dict(zip(uni["symbol"], uni["name"]))
    provider = get_provider("stock")
    frames = provider.bulk_history(list(uni["symbol"]))   # same request as scan(), served from the cache
    rs = rs_ratings({s: d for s, d in frames.items() if len(d) >= 130})
    mine = {s: t for s, t in follow.items() if market_of(s) == market}
    for s in mine:
        if s not in frames:
            frames[s] = provider.history(s)

    rows = props.head(TOP_PROPOSALS).to_dict("records")
    index_close = provider.history(MARKETS[market].index_symbol).get("Close")
    listed = list(props["symbol"]) if len(props) else []
    readings = {s: reading(frames.get(s), market, index_close) for s in listed}
    for r in rows:
        r["sector"] = sector_of(r["symbol"])
        r["reading"] = readings[r["symbol"]]
        if r["reading"]["pattern"]:
            r["chart"] = _chart(frames[r["symbol"]])
    before = state["latest"].get(market, {}).get("data", {})
    same_session = before.get("asOf") == as_of
    if same_session:   # a re-run, or a holiday: keep the previous comparison
        old_new = {p["symbol"] for p in before.get("proposals", []) if p.get("isNew")}
        old_all = {p["symbol"] for p in before.get("proposals", [])}
        for r in rows:
            r["isNew"] = r["symbol"] in old_new or r["symbol"] not in old_all
        dropped = before.get("dropped", [])
    else:
        old_all = {p["symbol"] for p in before.get("proposals", [])}
        for r in rows:
            r["isNew"] = bool(before) and r["symbol"] not in old_all
        dropped = sorted(old_all - set(props["symbol"] if len(props) else []))

    docs = {f"latest/{market}": {
        "asOf": as_of, "updatedAt": now, "source": source, "demo": SETTINGS.demo,
        "universe": status["universe"], "liquid": status["liquid"], "found": len(props),
        "proposals": rows, "dropped": dropped, "newSession": not same_session,
        "reached": [] if same_session or status.get("status") == "Correction"
                   else broke_out(before.get("proposals", []), frames, set(follow)),
    }}
    rest = chart_rows(props.iloc[TOP_PROPOSALS:].to_dict("records"), readings, frames)
    for i in range(0, max(len(rest), 1), CHARTS_PER_DOC):      # one document even when there are none, to replace an older one
        docs[f"latest/charts-{market}-{i // CHARTS_PER_DOC + 1}"] = {"asOf": as_of, "updatedAt": now, "stocks": rest[i:i + CHARTS_PER_DOC]}
    try:
        docs[f"latest/winners-{market}"] = {"updatedAt": now, "source": source, "demo": SETTINGS.demo, **lookalikes(
            {s: frames[s] for s in uni["symbol"] if s in frames}, market, names, dict(zip(uni["symbol"], uni["shariah"])), sector_of,
            as_of, state["latest"].get(f"winners-{market}", {}).get("data"))}
    except Exception:       # a study list only: its failure must not stop the update of held stocks
        log.exception("the look-alike list failed; the last saved one stays")
    docs[f"days/{as_of}-{market}"] = {
        "date": as_of, "market": market, "status": status.get("status"), "found": len(props),
        "proposals": [{k: r[k] for k in ("symbol", "name", "action", "score", "close", "entry", "stop")} for r in rows],
        # Every listed stock, also those without a pattern, because they are what a pattern is compared with.
        # A stock whose price for this session is late is left out. A re-run keeps what is saved and adds only those.
        "readings": {s: logged(r, as_of) for s, r in readings.items()
                     if s in frames and frames[s].index[-1].date().isoformat() == as_of}
                    | (state["days"].get(f"{as_of}-{market}", {}).get("data", {}).get("readings") or {}),
    }

    btc_df, cur, btc_source = btc_history()
    ov = market_overview()
    docs["latest/overview"] = {
        "updatedAt": now, "source": source, "demo": SETTINGS.demo, "markets": ov["markets"], "world": ov["world"],
        "charts": {k: _chart(provider.history(MARKETS[k].index_symbol)) for k in ("bursa", "us")} | {"crypto": _chart(btc_df)},
        "headlines": [{k: h[k] for k in ("title", "link", "source", "published")} for h in fetch_headlines()[:12]],
    }

    btc = bitcoin_signal()
    if "entry" in btc and len(btc_df):
        k = float(btc_df["Close"].iloc[-1]) / btc["close"]
        btc.update({f: btc[f] * k for f in ("close", "entry", "stop")})
    btc["reading"] = reading(btc_df, "crypto")
    docs["latest/btc"] = {**btc, "symbol": BTC, "currency": cur, "source": btc_source, "updatedAt": now}

    def prices(s):
        df = btc_df if market_of(s) == "crypto" else frames.get(s)
        if df is None:
            return closes(s)
        return df["Close"] if len(df) else None

    docs["latest/risk"] = risk_doc(state, prices, at, splits)

    for path, d in _stock_docs(mine, frames, rs, names, now, source, splits=splits, as_of=as_of,
                               index_close=index_close).items():
        docs[f"stocks/{path}"] = d
    coins = {s: t for s, t in follow.items() if market_of(s) == "crypto"}
    for path, d in _stock_docs(coins, {s: btc_df for s in coins}, {}, {s: "Bitcoin" for s in coins}, now,
                               btc_source, {s: cur for s in coins}).items():
        docs[f"stocks/{path}"] = d
    return {p: _clean(d) for p, d in docs.items()}


def write_update(docs: dict[str, dict], state: dict, out: Path) -> Path:
    """Write each document and a manifest ready for the app's database (path, file, version)."""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for path, doc in docs.items():
        col, i = path.split("/")
        f = out / f"{col}__{i}.json"
        f.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False))
        entry = {"op": "set", "path": path, "file_path": str(f)}
        version = state[col].get(i, {}).get("version")
        if version:
            entry["ifVersion"] = version
        files.append(entry)
    manifest = out / "manifest.json"
    manifest.write_text(json.dumps(files, indent=1))
    return manifest


def summary(docs: dict[str, dict], market: str) -> str:
    """Short text of what needs attention, for the daily message."""
    d = docs[f"latest/{market}"]
    m = docs["latest/overview"]["markets"].get(market, {})
    lines = [f"{MARKETS[market].name}: {m.get('status') or 'no market status'}; data as of close {d['asOf']} ({d['source']})"]
    if not d["newSession"]:
        lines.append("No new trading session since the last update.")
    new = [p["symbol"] for p in d["proposals"] if p["isNew"]]
    lines.append(f"{d['found']} proposals, {len(new)} new" + (f": {', '.join(new[:10])}" if new else ""))
    buys = [p["symbol"] for p in d["proposals"] if p["action"] == "BUY SETUP"]
    if buys:
        lines.append("Buy setups: " + ", ".join(buys[:10]))
    lines.append(f"Bitcoin: {docs['latest/btc']['signal']}")
    for p, s in docs.items():
        if p.startswith("stocks/") and s["level"] in ("act", "look"):
            lines.append(f"{'ACT' if s['level'] == 'act' else 'LOOK'} {s['symbol']} {s['name']}: {' '.join(s['notes'])}")
    return "\n".join(lines)
