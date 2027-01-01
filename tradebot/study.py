"""The full page on one listed stock: technical and company analysis, what may happen next, and the chart data.

`study` turns one proposal into a document for the app and two predictions for the record (5 and 20 sessions).
The signs for and against are taken from Minervini and O'Neil. They do not move the odds, the range or the chart, because
on 2022-2026 prices they made the odds worse. What they would say is saved as a second opinion and scored.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor

from pathlib import Path

import numpy as np
import pandas as pd

from . import forecast, fundamentals, suggest
from .daily import btc_history
from .analysis.indicators import atr, rsi, sma
from .analysis.trend_template import trend_template
from .backtest.paths import STEPS, volatility
from .config import MARKETS, SETTINGS
from .data.providers import get_provider
from .data.universe import load_universe
from .data.providers import last_close
from .links import tradingview_url
from .outlook import next_session

log = logging.getLogger(__name__)
BARS = 60                 # sessions drawn before today
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
POINT, MOST = 0.01, 0.05  # the second opinion: one point per sign, at most five
USUAL = 2.5               # signs for minus signs against of the average listed stock; the screen itself picks for them
CLEAR = 2                 # this far from the usual before we call it better or weaker
PER_DOC = 20              # the app's database takes at most 256 KB a document
MIN_PATHS = 40            # past cases needed to draw a "what if" line


def _money(v: float) -> str:
    return f"{v:,.0f}" if v >= 1000 else f"{v:.3f}" if v < 1 else f"{v:.2f}"


def technical(df: pd.DataFrame, p: dict, reading: dict, status: str | None,
              crypto: bool = False) -> tuple[list[tuple[str, int]], list[str]]:
    """(signs, sentences) from price and volume."""
    c, v = df["Close"], df["Volume"]
    close = float(c.iloc[-1])
    ma50, ma200 = float(sma(c, 50).iloc[-1]), float(sma(c, 200).iloc[-1])
    points, text = [], []
    tt = trend_template(df, p.get("rs"))
    checks = f"{p['trend_checks']} of 7" if crypto else f"{p['tt_passed']} of 8"
    text.append(f"Trend: passes {checks} Trend Template checks. The price is {close / ma50 - 1:+.0%} from its 50-day average "
                f"({_money(ma50)}) and {close / ma200 - 1:+.0%} from its 200-day average ({_money(ma200)}).")
    if tt.get("pct_from_high") is not None:
        off = -tt["pct_from_high"]
        text.append(("It is at its one-year high" if off < 0.005 else f"It is {off:.0%} below its one-year high") + f" and {tt['pct_above_low']:.0%} above its one-year low.")
    rs = p.get("rs")
    if rs is not None:
        text.append(f"Strength: stronger than about {rs:.0f}% of the market over the past year.")
        if rs >= 90:
            points.append(("Relative strength of 90 or more", 1))
    if not crypto and close / ma50 - 1 > SETTINGS.max_above_ma50 > 0:
        points.append(("Far above its 50-day average", -1))
    r = float(rsi(c).iloc[-1])
    text.append(f"Momentum: RSI {r:.0f}" + (", stretched after a fast rise." if r >= 75 else ", weak." if r <= 40 else ", normal."))
    move = c.diff()
    up, down = float(v.where(move > 0, 0).tail(50).sum()), float(v.where(move < 0, 0).tail(50).sum())
    dry = float(v.tail(10).mean() / v.tail(50).mean()) if v.tail(50).mean() > 0 else None
    if down > 0:
        k = up / down
        k = round(k, 2)
        text.append(f"Volume: {k:.2f} units traded on rising days for each one on falling days over 50 days"
                    + (", a sign of buying." if k >= 1.25 else ", a sign of selling." if k <= 0.8 else ", balanced."))
        if k >= 1.25:
            points.append(("More volume on rising days", 1))
        elif k <= 0.8:
            points.append(("More volume on falling days", -1))
    vol = volatility(c)
    calm = float(np.log(c).diff().tail(10).std() / vol.iloc[-1])
    if dry is not None and dry <= 0.8 and calm <= 0.8:
        points.append(("Price and volume have gone quiet", 1))
        text.append(f"The price has tightened and volume is {1 - dry:.0%} below normal, which often comes before a larger move, up or down.")
    text.append(f"A normal day moves it about {float(atr(df).iloc[-1]) / close:.1%}.")
    stage = reading.get("stage")
    if stage in ("near", "confirmed"):
        points.append((f"{'Close to' if stage == 'near' else 'Broke out of'} a chart pattern's buy point", 1))
    elif stage in ("failed", "fell back"):
        points.append(("A chart pattern failed or fell back", -1))
    for bias, sign in (("bullish", 1), ("bearish", -1)):
        if any(k.get("bias") == bias and k.get("confirmed") for k in reading.get("candles") or []):
            points.append((f"A confirmed {bias} candle", sign))
    if status == "Confirmed Uptrend":
        points.append(("The market is in a confirmed uptrend", 1))
    elif status == "Correction":
        points.append(("The market is in a correction", -1))
    return points, text


def levels(df: pd.DataFrame, p: dict) -> tuple[float | None, float, str]:
    """(buy point still ahead or None, the level below that proves the idea wrong, its name)."""
    close = float(df["Close"].iloc[-1])
    buy = p["entry"] if p["entry"] > close * (1 + 1e-6) else None
    if p["stop"] < close * (1 - 1e-6):
        return buy, p["stop"], "stop"
    low = max(float(df["Low"].tail(10).min()) * 0.995, close * (1 - SETTINGS.max_stop_pct))
    return buy, round(min(low, close * 0.99), 4), "support"


def _round(a) -> list[float]:
    return [float(f"{x:.5g}") for x in a]


def predict(df: pd.DataFrame, market: str, p: dict, points: list[tuple[str, int]]) -> tuple[dict, list[dict]] | None:
    """(what the app draws, one record per horizon). None without enough prices."""
    net = sum(x for _, x in points) - (0 if market == "crypto" else USUAL)
    second = max(-MOST, min(MOST, net * POINT))
    lean = "Signs better than usual" if net >= CLEAR else "Signs weaker than usual" if net <= -CLEAR else "Signs about usual"
    buy, stop, kind = levels(df, p)
    calls, close = [], float(df["Close"].iloc[-1])
    for h in forecast.HORIZONS:
        c = forecast.market_call(df, market, p["symbol"], horizon=h)
        if c is None:
            return None
        paths = forecast.scaled_paths(market, p["symbol"], c["vol"])[:, :h]
        up, down = forecast.first_touch(paths, buy / close if buy else None, stop / close)
        c.update(p=round(min(0.95, max(0.05, c["base"] + second)), 3), by=forecast.VERSION, name=p["name"], buy=buy, stop=stop, stopKind=kind,
                 pBuy=round(float(up.mean()), 3) if buy else None, pStop=round(float(down.mean()), 3),
                 lean=lean, points=points)
        c["fan"] = {f"q{int(q * 100)}": _round(x * close) for q, x in
                    zip((0.1, 0.5, 0.9), np.quantile(paths, (0.1, 0.5, 0.9), axis=0))}
        calls.append(c)
    paths = forecast.scaled_paths(market, p["symbol"], calls[0]["vol"])
    fan = np.vstack([np.ones(len(QUANTILES)), np.quantile(paths, QUANTILES, axis=0).T]) * close
    out = {"steps": STEPS, "bands": {f"q{int(q * 100)}": _round(fan[:, i]) for i, q in enumerate(QUANTILES)}}
    up, down = first = forecast.first_touch(paths, buy / close if buy else None, stop / close)
    for name, hit in zip(("ifBuy", "ifStop"), first):
        if hit.sum() >= MIN_PATHS:
            out[name] = _round(np.r_[1, np.median(paths[hit], axis=0)] * close)
    return out, calls


def _pattern(reading: dict) -> str:
    return reading["pattern"] if reading["pattern"] == "VCP" else reading["pattern"].lower()


def _share(p: float) -> str:
    return "less than 1%" if 0 < p < 0.005 else f"{p:.0%}"


def sentences(calls: list[dict], reading: dict, vcp: bool = False) -> list[str]:
    """The prediction in words."""
    week, month = calls
    crypto = week["market"] == "crypto"
    soon, later, within = ("Next 5 days", "Next 20 days", "Within 20 days") if crypto else \
        ("Next week (5 sessions)", "Next 4 weeks (20 sessions)", "Within 4 weeks")
    who = f"past 5-day spells since {week['years'][0]}" if crypto else "past stocks that passed this screen"
    out = [f"{soon}: likely between {_money(week['low'])} and {_money(week['high'])}. {week['base']:.0%} of {who} closed higher.",
           f"{later}: likely between {_money(month['low'])} and {_money(month['high'])}. {month['base']:.0%} closed higher."]
    word = "the stop" if month["stopKind"] == "stop" else "support"
    if month["buy"]:
        neither = max(0.0, 1 - month["pBuy"] - month["pStop"])
        out.append(f"{within}: {_share(month['pBuy'])} chance it closes at the buy point of {_money(month['buy'])} first, "
                   f"{_share(month['pStop'])} that it closes at {word} of {_money(month['stop'])} first, {_share(neither)} neither.")
    else:
        out.append(f"It is already at or above the bot's buy point. {within}: {_share(month['pStop'])} chance of a close at {word} of {_money(month['stop'])}.")
    out.append(f"{week['lean']}. Going by the signs alone the chance of a rise would be {week['p']:.0%} next "
               f"{'5 days' if crypto else 'week'}. That is an untested second opinion, saved to see if it does better.")
    if reading.get("pattern") and reading.get("stage") in ("forming", "near"):
        out.append(f"Chart pattern: the {_pattern(reading)} is complete if the price closes above {_money(reading['pivot'])} on at least "
                   f"1.4 times normal volume. A close below {_money(reading['fail'])} proves it wrong.")
    elif reading.get("pattern") and reading.get("stage") in ("confirmed", "weak"):
        out.append(f"Chart pattern: it has left its {_pattern(reading)}. It should now stay above {_money(reading['pivot'])}. "
                   f"A close below {_money(reading['fail'])} proves it wrong.")
    else:
        out.append("Chart pattern: none is active, so no pattern is predicted."
                   + (" The screen's looser VCP check does see the price tightening." if vcp else ""))
    return out


def bars(df: pd.DataFrame) -> dict:
    d = df.tail(BARS)
    ma = sma(df["Close"], 50).tail(BARS)
    return {"dates": [x.date().isoformat() for x in d.index], "o": _round(d["Open"]), "h": _round(d["High"]), "l": _round(d["Low"]),
            "c": _round(d["Close"]), "v": [round(x) for x in d["Volume"]], "ma50": [None if pd.isna(x) else float(f"{x:.5g}") for x in ma]}


def study(df: pd.DataFrame, market: str, p: dict, status: str | None, accounts: dict, folder=None) -> tuple[dict, list[dict]]:
    """(app document, predictions to record) for one proposal row that already carries its chart `reading`."""
    as_of = df.index[-1].date().isoformat()
    reading = p.get("reading") or {}
    crypto = market == "crypto"
    points, tech = technical(df, p, reading, status, crypto)
    company = {"points": [], "text": ["Bitcoin has no company accounts."], "quarters": [], "results": None} if crypto \
        else fundamentals.assess(accounts, float(df["Close"].iloc[-1]), as_of)
    points = points + company.pop("points")
    doc = {"symbol": p["symbol"], "name": p["name"], "link": tradingview_url(p["symbol"]), "bars": bars(df),
           "technical": tech, "company": company, "points": points,
           "suggest": suggest.bitcoin(p["action"]) if crypto else suggest.suggest(market, p | {"close": float(df["Close"].iloc[-1])}, points, company, status, as_of)}
    result = predict(df, market, p, points)
    calls = []
    if result:
        picture, calls = result
        for c in calls:
            c.update(pattern=reading.get("pattern"), stage=reading.get("stage"), status=status, action=p["action"], results=company["results"],
                     suggest=doc["suggest"]["call"])
        doc["forecast"] = picture | {"text": sentences(calls, reading, bool(p.get("vcp"))), "lean": calls[0]["lean"],
                                     **{k: calls[1][k] for k in ("buy", "stop", "stopKind", "pBuy", "pStop")},
                                     "p": [c["p"] for c in calls], "base": [c["base"] for c in calls], "cases": calls[0]["cases"]}
    if folder:
        doc["before"] = forecast.lookback(folder, p["symbol"])
    return doc, calls


def studies(market: str, rows: list[dict], frames: dict, status: str | None, as_of: str, folder=None) -> tuple[dict[str, dict], list[dict]]:
    """({document path: document}, predictions) for the listed proposals. One bad stock never stops the others."""
    with ThreadPoolExecutor(max_workers=4) as ex:
        accounts = dict(zip([r["symbol"] for r in rows],
                            ex.map(lambda r: {} if SETTINGS.demo else fundamentals.fetch(r["symbol"]), rows)))
    items, calls = [], []
    for r in rows:
        df = frames.get(r["symbol"])
        if df is None or len(df) < 220 or df.index[-1].date().isoformat() != as_of:
            continue                   # a late price: never predict from an older close
        try:
            doc, new = study(df, market, r, status, accounts[r["symbol"]], folder)
        except Exception as e:
            log.warning("analysis of %s failed: %s: %s", r["symbol"], type(e).__name__, e)
            continue
        items.append(doc)
        calls += new
    docs, by = {}, {r["symbol"]: r for r in rows}
    top = suggest.advice(market, [(by[x["symbol"]] | {"close": x["bars"]["c"][-1]}, x["suggest"]) for x in items], status)
    for i in range(0, max(len(items), 1), PER_DOC):
        docs[f"latest/study-{market}-{i // PER_DOC + 1}"] = {"asOf": as_of, "market": market, "stocks": items[i:i + PER_DOC]}
    docs[f"latest/study-{market}-1"]["advice"] = top
    return docs, calls


def bitcoin(btc: dict, folder=None) -> tuple[dict[str, dict], list[dict]]:
    """The same page for Bitcoin, drawn in ringgit. Its predictions are saved in dollars, so the exchange rate can't
    change a result."""
    df, currency, _ = btc_history()
    if not len(df) or btc.get("entry") is None:
        return {}, []
    row = {"symbol": "BTC/MYR", "name": "Bitcoin", "action": btc["signal"], "entry": btc["entry"], "stop": btc["stop"], "rs": None,
           "trend_checks": btc["trend_checks"], "reading": btc.get("reading")}
    doc, calls = study(df, "crypto", row, btc.get("status"), {}, None)
    usd = get_provider("stock").history("BTC-USD")
    if folder:
        doc["before"] = forecast.lookback(folder, "BTC-USD")
    if not len(usd) or usd.index[-1] != df.index[-1]:
        calls = []
    for c in calls:
        k = float(usd["Close"].iloc[-1]) / c["start"]
        c.update({x: round(c[x] * k, 2) for x in ("start", "low", "high", "buy", "stop") if c.get(x)},
                 symbol="BTC-USD", id=forecast.call_id(c["made"], "crypto", "BTC-USD", c["horizon"]),
                 fan={q: _round(np.array(v) * k) for q, v in c["fan"].items()})
    return {"latest/study-crypto-1": {"asOf": df.index[-1].date().isoformat(), "market": "crypto", "currency": currency, "stocks": [doc]}}, calls


KEEP = ("id", "made", "market", "symbol", "name", "horizon", "start", "p", "base", "low", "high", "lean", "pattern", "stage", "buy",
        "stop", "pBuy", "pStop", "fan", "end", "close", "k", "ret", "idx", "up", "beat", "inRange", "first", "path", "why")


def predictions_doc(folder: Path, market: str) -> dict:
    """What the app's Predictions page shows for one market."""
    done = [r for r in forecast.finished(folder) if r["market"] == market and r.get("points") is not None]
    results = forecast.load_results(folder)
    waiting = [c for c in forecast.load_calls(folder) if c["market"] == market and c["id"] not in results and c.get("points") is not None]
    return {"market": market, "score": forecast.scorecard(folder, market),
            "finished": [{k: r[k] for k in KEEP if r.get(k) is not None} for r in done[-40:][::-1]],
            "waiting": len(waiting),
            "open": [{k: c[k] for k in ("made", "symbol", "name", "horizon", "start", "p", "base", "low", "high") if c.get(k) is not None}
                     for c in waiting[::-1][:100]]}


def in_time(call: dict, now: pd.Timestamp | None = None) -> bool:
    """False when a later session has already closed, so part of the answer is known."""
    closed = last_close(call["symbol"], now).date()
    made = pd.Timestamp(call["made"]).date()
    return closed <= made if call["market"] == "crypto" else closed < next_session(call["market"], call["made"])


def run(market: str, out: Path, folder: Path) -> tuple[dict[str, dict], dict]:
    """After the daily update: score what is due, study today's list, save the new predictions.

    `out` is the folder of that update. Returns (documents, counts)."""
    latest = json.loads((Path(out) / f"latest__{market}.json").read_text())
    btc = json.loads((Path(out) / "latest__btc.json").read_text())
    overview = json.loads((Path(out) / "latest__overview.json").read_text())
    if SETTINGS.demo or latest["demo"]:
        raise SystemExit("Demo data: predictions are never made or saved from it.")
    folder, provider = Path(folder), get_provider("stock")
    listed = list(load_universe(market)["symbol"])
    frames = provider.bulk_history(listed)            # the same request as the daily update, served from the cache
    index = MARKETS[market].index_symbol
    done, waiting = forecast.load_results(folder), {}
    for c in forecast.load_calls(folder):
        if c["id"] not in done and c["market"] in (market, "crypto"):
            waiting[c["symbol"]] = c["market"]
    for s in {*waiting, index, "BTC-USD"} - set(frames):    # also stocks that have left the list since
        try:
            frames[s] = provider.history(s)
        except Exception as e:                        # delisted: no prices, so its call is closed unscored in time
            log.warning("no prices for %s: %s", s, type(e).__name__)
            frames[s] = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([]), dtype=float)
    scored = forecast.score_due(folder, {s: frames[s] for s in {*waiting, index}})

    status = overview["markets"].get(market, {}).get("status")
    docs, calls = studies(market, latest["proposals"], frames, status, latest["asOf"], folder)
    more, coin = bitcoin(btc, folder)
    docs |= more
    outlook = [forecast.market_call(frames[index], market, index, horizon=h) for h in (1, 5)]
    outlook += [forecast.market_call(frames["BTC-USD"], "crypto", "BTC-USD", horizon=1)]
    fresh = frames[index].index[-1].date().isoformat() == latest["asOf"] if len(frames[index]) else False
    calls = [c for c in calls + coin + outlook if c and (c["market"] == "crypto" or fresh or c["symbol"] != index)]
    new = [c for c in calls if in_time(c)]
    saved = forecast.record_calls(new, folder)
    for m in (market, "crypto"):
        docs[f"latest/predictions-{m}"] = predictions_doc(folder, m) | {"asOf": latest["asOf"]}
    return docs, {"stocks": sum(len(d["stocks"]) for p, d in docs.items() if p.startswith(f"latest/study-{market}")),
                  "listed": len(latest["proposals"]), "saved": len(saved), "late": len(calls) - len(new), "scored": len(scored), "results": scored,
                  "advice": docs[f"latest/study-{market}-1"]["advice"]}
