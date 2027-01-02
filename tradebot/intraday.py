"""Light price check while a market is open: has a followed stock or buy setup reached or come near its level?

It reads the same exported app data as the daily run, asks for prices of those few stocks only, and
writes nothing to the app. What it already reported today is kept in a small private file. The daily
run after the close still decides whether a level was really broken on closing prices.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .alerts import (MAX_CHASE, MAX_PAGE, MAX_SETUPS, TITLES, AlertNotSent, _price, label, level_alerts, loss_alert, sell_advice,
                     send, with_links)
from .config import MARKETS, SETTINGS, TIMEZONES
from .daily import at_or_above, at_or_below, broke_out, doc_id, luno_last, stored_splits, tracked
from .strategy.proposals import too_far_above
from .trading.risk import market_of
from .trading.splits import merge

MAX_LEVEL_AGE = 7     # days: older buy setups are out of date
QUIET_DAYS = 5        # a heads-up or target seen during trading is not repeated within this many days
LASTING = ("near-stop", "near-loss", "near-target", "near-buy", "target")


def todays_bars(symbols: list[str], today: pd.Timestamp) -> tuple[dict, dict, bool]:
    """(bars, splits, answered). Bars are daily and include today's unfinished one; stocks that have not traded
    today are left out. `answered` says if the source returned any prices at all, old ones included."""
    import yfinance as yf

    from .data.providers import _clean, split_events

    if not symbols:
        return {}, {}, True
    raw = yf.download(symbols, period="4mo", group_by="ticker", auto_adjust=True, actions=True, threads=True,
                      progress=False)
    out, splits, answered = {}, {}, False
    for s in symbols:
        try:
            sub = raw[s] if isinstance(raw.columns, pd.MultiIndex) else raw
            df = _clean(sub)
        except KeyError:
            continue
        answered = answered or len(df) > 0
        splits[s] = split_events(sub)
        if len(df) and df.index[-1].normalize() == today:
            out[s] = df
    return out, splits, answered


def find(market: str, state: dict, frames: dict[str, pd.DataFrame], btc: float | None, today: pd.Timestamp,
         reported: set[str], splits: dict | None = None, missing: frozenset | set = frozenset()) -> list[dict]:
    """New events as {"key", "kind", "text"}. `reported` holds today's keys from earlier checks, `missing`
    the symbols that should have a price now but don't."""
    known = stored_splits(state)
    follow = tracked(state, known | {s: merge(known.get(s), x) for s, x in (splits or {}).items()})
    out = []
    overview = state["latest"].get("overview", {}).get("data", {}).get("markets", {})

    for s, t in follow.items():
        m = market_of(s)
        last = btc if m == "crypto" else float(frames[s]["Close"].iloc[-1]) if s in frames else None
        doc = state["stocks"].get(doc_id(s), {}).get("data", {})
        seen = reported | {f"{s}|{k}" for k in doc.get("alerted") or []}   # the daily run reported these
        name = f"{doc['name']} ({s})" if doc.get("name") else s

        held = {mode: t[mode] for mode in ("manual", "paper") if t.get(mode)}
        if last is None:
            key = f"{s}|noprice"
            if held and s in missing and key not in seen:
                out.append({"key": key, "kind": "unchecked", "text": f"NOT CHECKED {name}: no price from today, so your "
                            "stop could not be checked. It may not have traded yet, or the price source failed. "
                            "Look at it at your broker."})
            continue
        change = last / float(frames[s]["Close"].iloc[-2]) - 1 if s in frames and len(frames[s]) > 1 else None
        for mode, position in held.items():
            stop = position.get("stop")
            key = f"{s}|stop:{mode}:{stop:g}" if stop else None
            if key and at_or_below(last, stop) and key not in seen:
                out.append({"key": key, "kind": "stop", "text": f"STOP {name}: {label(mode)}now {_price(last)}, at or below "
                                                                f"your stop of {_price(stop)}. {sell_advice(change)}"})
            key = f"{s}|loss:{mode}"
            text = None if stop or key in seen else loss_alert(name, mode, "now", last, position["avg_cost"], change)
            if text:
                out.append({"key": key, "kind": "loss", "text": text})
        decision = t.get("decision") or {}
        entry = decision.get("entry")
        key = f"{s}|buy:{entry:g}" if entry else None
        if key and not held and decision.get("action") in ("buy", "watch") and at_or_above(last, entry) and key not in seen:
            if last > entry * (1 + MAX_CHASE):
                advice = f"Already {last / entry - 1:.0%} above it, so the rule is not to chase."
            elif s in frames and too_far_above(last, float(frames[s]["Close"].tail(50).mean())):
                advice = f"It is {too_far_above(last, float(frames[s]['Close'].tail(50).mean()))}, so the rule is not to chase."
            elif overview.get(m, {}).get("status") == "Correction":
                advice = "This market is in a correction, so the rules say wait."
            else:
                advice = "Check the volume first; the close decides if the breakout holds."
            out.append({"key": key, "kind": "buy", "text": f"BUY POINT {name}: now {_price(last)}, buy point "
                                                           f"{_price(entry)}. {advice}"})
        already = {k.split("|", 1)[1] for k in seen if k.startswith(f"{s}|")}
        _, heads_up = level_alerts(name, m, held, decision, last, already, False, overview.get(m, {}).get("status"))
        out += [{**a, "key": f"{s}|{a['key']}"} for a in heads_up]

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
    order = list(TITLES)
    return sorted(out, key=lambda e: order.index(e["kind"]))


def run(market: str, state: dict, sent_file: Path, chat_file: Path | None, now: pd.Timestamp | None = None) -> str:
    """Check, send at most one message, remember what was sent. chat_file None only shows the result."""
    if SETTINGS.demo:
        return "Demo data: price checks need real prices."
    today = (now or pd.Timestamp.now(tz="UTC")).tz_convert(TIMEZONES[market]).tz_localize(None).normalize()
    follow = tracked(state)
    latest = state["latest"].get(market, {}).get("data", {})
    wanted = {s for s in follow if market_of(s) == market}
    wanted |= {p["symbol"] for p in latest.get("proposals", []) if p.get("action") == "BUY SETUP"}
    index = MARKETS[market].index_symbol   # shows if the market trades today when no followed stock has a price
    frames, splits, answered = todays_bars(sorted(wanted | {index}), today) if wanted else ({}, {}, True)
    coins = any(market_of(s) == "crypto" for s in follow)
    btc = luno_last() if coins else None
    # Old prices only, for every symbol: a holiday. No prices at all: the source failed, so say it.
    missing = wanted - set(frames) if frames or not answered else set()
    if btc is None:
        missing |= {s for s in follow if market_of(s) == "crypto"}
    frames.pop(index, None)
    splits.pop(index, None)

    sent_file = Path(sent_file)
    sent = json.loads(sent_file.read_text()) if sent_file.exists() else {}
    day = today.date().isoformat()
    # Bitcoin is checked in every market's run, so all of the day's keys count for both.
    reported = {k for m, v in sent.items() if m != "recent" and v["date"] == day for k in v["keys"]}
    since = (today - pd.Timedelta(days=QUIET_DAYS)).date().isoformat()
    recent = {k: d for k, d in sent.pop("recent", {}).items() if d > since}
    events = find(market, state, frames, btc, today, reported | set(recent), splits, missing)

    checked = f"{MARKETS[market].name}: {len(frames)} of {len(wanted)} stocks have a price from today."
    if wanted and not frames:
        checked += (" No followed stock traded yet." if answered and missing else
                    " The market looks closed today." if answered else " The price source failed.")
    if coins and btc is None:
        checked += " No Bitcoin price."
    if not events:
        return f"{checked}\nNothing new, so nothing was sent."
    lines = [with_links(e["text"], [e["key"].split("|")[0]]) for e in events]
    note = "Price during trading, delayed up to about 15 minutes. No order was placed; you decide."
    text = "\n".join([*lines, note])
    if chat_file is None:
        return f"{checked}\n{text}\nNot sent (dry run)."

    def remember(done: list[dict]) -> None:
        old = sent.get(market, {})
        keys = (old["keys"] if old.get("date") == day else []) + [e["key"] for e in done]
        sent[market] = {"date": day, "keys": keys}
        recent.update({e["key"]: day for e in done if e["kind"] in LASTING})
        sent_file.parent.mkdir(parents=True, exist_ok=True)
        sent_file.write_text(json.dumps({**sent, "recent": recent}))

    # One message, or more when they don't fit, so that no alert is cut. Only what was sent is remembered.
    start = 0
    while start < len(events):
        end, size = start + 1, len(lines[start])
        while end < len(events) and size + len(lines[end]) + len(note) < MAX_PAGE:
            size += len(lines[end]) + 1
            end += 1
        try:
            send(TITLES[events[start]["kind"]], "\n".join([*lines[start:end], note]), chat_file)
        except (AlertNotSent, OSError) as e:   # keep the alerts readable, so they can be passed on another way
            unsent = "\n".join([*lines[start:], note])
            raise AlertNotSent(f"{e}\n{unsent}") from None
        remember(events[start:end])
        start = end
    return f"{checked}\n{text}\nSent {len(events)} alert(s) to the phone."
