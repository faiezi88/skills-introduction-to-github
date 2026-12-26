"""Light price check while a market is open: has a followed stock or buy setup reached its level?

It reads the same exported app data as the daily run, asks for prices of those few stocks only, and
writes nothing to the app. What it already reported today is kept in a small private file. The daily
run after the close still decides whether a level was really broken on closing prices.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .alerts import MAX_CHASE, MAX_SETUPS, AlertNotSent, _price, send
from .config import MARKETS, SETTINGS
from .daily import broke_out, doc_id, luno_last, tracked
from .trading.risk import market_of

TIMEZONES = {"bursa": "Asia/Kuala_Lumpur", "us": "America/New_York"}
MAX_LEVEL_AGE = 7     # days: older buy setups are out of date


def todays_bars(symbols: list[str], today: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Daily bars including today's unfinished one. Stocks that have not traded today are left out."""
    import yfinance as yf

    from .data.providers import _clean

    if not symbols:
        return {}
    raw = yf.download(symbols, period="4mo", group_by="ticker", auto_adjust=True, threads=True, progress=False)
    out = {}
    for s in symbols:
        try:
            df = _clean(raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw)
        except KeyError:
            continue
        if len(df) and df.index[-1].normalize() == today:
            out[s] = df
    return out


def find(market: str, state: dict, frames: dict[str, pd.DataFrame], btc: float | None, today: pd.Timestamp,
         reported: set[str]) -> list[dict]:
    """New events as {"key", "kind", "text"}. `reported` holds today's keys from earlier checks."""
    follow = tracked(state)
    out = []
    overview = state["latest"].get("overview", {}).get("data", {}).get("markets", {})

    for s, t in follow.items():
        m = market_of(s)
        last = btc if m == "crypto" else float(frames[s]["Close"].iloc[-1]) if s in frames else None
        if last is None:
            continue
        doc = state["stocks"].get(doc_id(s), {}).get("data", {})
        seen = reported | {f"{s}|{k}" for k in doc.get("alerted") or []}   # the daily run reported these
        name = f"{doc['name']} ({s})" if doc.get("name") else s

        held = {mode: t[mode] for mode in ("manual", "paper") if t.get(mode)}
        for mode, position in held.items():
            stop = position.get("stop")
            key = f"{s}|stop:{mode}:{stop:g}" if stop else None
            if key and last <= stop and key not in seen:
                label = "" if mode == "manual" else "paper trade, "
                out.append({"key": key, "kind": "stop", "text": f"STOP {name}: {label}now {_price(last)}, at or below "
                                                                f"your stop of {_price(stop)}. The rule is to sell."})
        decision = t.get("decision") or {}
        entry = decision.get("entry")
        key = f"{s}|buy:{entry:g}" if entry else None
        if key and not held and decision.get("action") in ("buy", "watch") and last >= entry and key not in seen:
            if last > entry * (1 + MAX_CHASE):
                advice = f"Already {last / entry - 1:.0%} above it, so the rule is not to chase."
            elif overview.get(m, {}).get("status") == "Correction":
                advice = "This market is in a correction, so the rules say wait."
            else:
                advice = "Check the volume first; the close decides if the breakout holds."
            out.append({"key": key, "kind": "buy", "text": f"BUY POINT {name}: now {_price(last)}, buy point "
                                                           f"{_price(entry)}. {advice}"})

    latest = state["latest"].get(market, {}).get("data", {})
    fresh = latest.get("asOf") and (today - pd.Timestamp(latest["asOf"])).days <= MAX_LEVEL_AGE
    if fresh and overview.get(market, {}).get("status") != "Correction":
        # Volume so far must already beat a strong full day, so nothing has to be estimated.
        hits = [h for h in broke_out(latest.get("proposals", []), frames, set(follow))
                if f"{h['symbol']}|setup" not in reported][:MAX_SETUPS]
        for h in hits:
            out.append({"key": f"{h['symbol']}|setup", "kind": "setup",
                        "text": f"BOT SETUP {h['name']} ({h['symbol']}): now {_price(h['close'])}, buy point "
                                f"{_price(h['entry'])}, volume already {h['volRatio']:.1f}x a normal full day."})
    order = {"stop": 0, "buy": 1, "setup": 2}
    return sorted(out, key=lambda e: order[e["kind"]])


def run(market: str, state: dict, sent_file: Path, chat_file: Path | None, now: pd.Timestamp | None = None) -> str:
    """Check, send at most one message, remember what was sent. chat_file None only shows the result."""
    if SETTINGS.demo:
        return "Demo data: price checks need real prices."
    today = (now or pd.Timestamp.now(tz="UTC")).tz_convert(TIMEZONES[market]).tz_localize(None).normalize()
    follow = tracked(state)
    latest = state["latest"].get(market, {}).get("data", {})
    wanted = {s for s in follow if market_of(s) == market}
    wanted |= {p["symbol"] for p in latest.get("proposals", []) if p.get("action") == "BUY SETUP"}
    frames = todays_bars(sorted(wanted), today)
    coins = any(market_of(s) == "crypto" for s in follow)
    btc = luno_last() if coins else None

    sent_file = Path(sent_file)
    sent = json.loads(sent_file.read_text()) if sent_file.exists() else {}
    day = today.date().isoformat()
    # Bitcoin is checked in every market's run, so all of the day's keys count for both.
    reported = {k for v in sent.values() if v["date"] == day for k in v["keys"]}
    events = find(market, state, frames, btc, today, reported)

    checked = f"{MARKETS[market].name}: {len(frames)} of {len(wanted)} stocks have a price from today."
    if wanted and not frames:
        checked += " Either the market is closed or the price source failed."
    if coins and btc is None:
        checked += " No Bitcoin price."
    if not events:
        return f"{checked}\nNothing new, so nothing was sent."
    text = "\n".join([e["text"] for e in events]
                     + ["Price during trading, delayed up to about 15 minutes. No order was placed; you decide."])
    if chat_file is None:
        return f"{checked}\n{text}\nNot sent (dry run)."
    stop = events[0]["kind"] == "stop"
    try:
        send("Stop reached" if stop else "Buy point reached", text, chat_file)
    except (AlertNotSent, OSError) as e:       # keep the alerts readable, so they can be passed on another way
        raise AlertNotSent(f"{e}\n{text}") from None
    old = sent.get(market, {})
    keys = (old["keys"] if old.get("date") == day else []) + [e["key"] for e in events]
    sent[market] = {"date": day, "keys": keys}
    sent_file.parent.mkdir(parents=True, exist_ok=True)
    sent_file.write_text(json.dumps(sent))
    return f"{checked}\n{text}\nSent {len(events)} alert(s) to the phone."
