"""Phone alerts: what changed since the last daily run that is worth a message.

`find_alerts` compares the documents of a daily run with the ones stored before it, so each event is
sent once: a stock reached its buy point or stop, or a market changed direction. It uses closing
prices from the free, delayed feeds, not live ones. `send` delivers one message through a Telegram bot.

Whoever has the bot token can write as the bot, so it is read from the environment variable
TELEGRAM_BOT_TOKEN, never committed to this public repository and never printed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import MARKETS
from .daily import BREAKOUT_VOLUME, tracked
from .trading.risk import market_of

TELEGRAM_URL = "https://api.telegram.org"
MAX_TEXT = 3900       # Telegram allows 4096 characters, and the tracker link still has to fit
TRACKER_URL = "https://claude.ai/artifact/PAr1d7sg7cDxmRwKAgetJr"
MAX_CHASE = 0.05      # O'Neil: don't buy more than 5% above the buy point
RESET_GAP = 0.03      # move this far back before the same level can alert again
MAX_SETUPS = 5        # new bot setups named in one message
INDEX_NAMES = {"bursa": "Bursa (KLCI)", "us": "US (S&P 500)", "crypto": "Bitcoin",
               "us:^IXIC": "US (Nasdaq)"}


def _price(x: float) -> str:
    if x >= 1000:
        return f"{x:,.0f}"
    return f"{x:.2f}" if x >= 10 else f"{x:.3f}"


def split_note(position: dict) -> str:
    return " This share was split and your stop may not be converted right, so check it first." if position.get("check") else ""


def _market_changes(docs: dict, state: dict) -> list[dict]:
    old = state["latest"].get("overview", {}).get("data", {}).get("markets", {})
    out = []
    for key, m in docs["latest/overview"]["markets"].items():
        before = old.get(key, {})
        previous = before.get("status") or before.get("lastStatus")
        status = m.get("status")
        if not status:                     # no index data today: remember the last known direction
            m["lastStatus"] = previous
        elif previous and status != previous:
            out.append({"kind": "market", "text": f"{INDEX_NAMES.get(key, key)}: {previous} -> {status}."})
    return out


def _stock_alerts(doc: dict, followed: dict, before: dict, market_status: str | None) -> list[dict]:
    """Alerts for one followed stock. Records the levels already reported in doc["alerted"]."""
    already = set(before.get("alerted") or [])
    close = doc.get("close")
    if close is None:                      # no price today: keep what was reported
        doc["alerted"] = sorted(already)
        return []
    name, active, out = f"{doc['name']} ({doc['symbol']})", set(), []

    held = {mode: followed[mode] for mode in ("manual", "paper") if followed.get(mode)}
    for mode, position in held.items():
        stop = position.get("stop")
        if not stop:
            continue
        if position.get("check"):
            key = f"split:{mode}:{stop:g}"
            active.add(key)
            if key not in already:
                label = "" if mode == "manual" else " for the paper trade"
                out.append({"kind": "split", "text": f"SPLIT {name}: the number of shares changed. Check your stop{label}: "
                                                     f"the tracker now uses {_price(stop)}. Save it again to confirm."})
        key = f"stop:{mode}:{stop:g}"
        if close <= stop:
            active.add(key)
            if key not in already:
                label = "" if mode == "manual" else "paper trade, "
                out.append({"kind": "stop", "text": f"STOP {name}: {label}closed at {_price(close)}, at or below "
                                                    f"your stop of {_price(stop)}. The rule is to sell.{split_note(position)}"})
        elif key in already and close <= stop * (1 + RESET_GAP):
            active.add(key)

    decision = followed.get("decision") or {}
    entry = decision.get("entry")
    if not held and entry and decision.get("action") in ("buy", "watch"):
        key = f"buy:{entry:g}"
        if close >= entry:
            active.add(key)
            if key not in already:
                volume = doc.get("volRatio")
                if close > entry * (1 + MAX_CHASE):
                    advice = f"Already {close / entry - 1:.0%} above it, so the rule is not to chase."
                elif market_status == "Correction":
                    advice = "This market is in a correction, so the rules say wait."
                elif volume is not None and volume >= BREAKOUT_VOLUME:
                    advice = f"Volume confirms it ({volume:.1f}x normal)."
                else:
                    advice = "Volume does not confirm it yet."
                out.append({"kind": "buy", "text": f"BUY POINT {name}: closed at {_price(close)}, buy point "
                                                   f"{_price(entry)}. {advice}"})
        elif key in already and close >= entry * (1 - RESET_GAP):
            active.add(key)
    doc["alerted"] = sorted(active)
    return out


def _new_setups(latest: dict) -> list[dict]:
    hits = latest.get("reached") or []
    if not hits:
        return []
    named = ", ".join(f"{h['symbol']} {_price(h['close'])} (buy point {_price(h['entry'])})" for h in hits[:MAX_SETUPS])
    more = f" and {len(hits) - MAX_SETUPS} more in the tracker" if len(hits) > MAX_SETUPS else ""
    return [{"kind": "setup", "text": f"Bot setups that broke out on strong volume: {named}{more}."}]


def find_alerts(docs: dict[str, dict], state: dict, market: str) -> dict:
    """{"demo", "title", "message", "alerts"} for one run. Also marks the stock
    documents with the levels already reported, so the next run stays quiet about them."""
    follow = tracked(state)
    markets = docs["latest/overview"]["markets"]
    stocks = []
    for path, doc in docs.items():
        if path.startswith("stocks/"):
            before = state["stocks"].get(path.split("/", 1)[1], {}).get("data", {})
            status = markets.get(market_of(doc["symbol"]), {}).get("status")
            stocks += _stock_alerts(doc, follow.get(doc["symbol"], {}), before, status)
    latest = docs[f"latest/{market}"]
    alerts = ([a for a in stocks if a["kind"] == "stop"] + _market_changes(docs, state)
              + [a for a in stocks if a["kind"] in ("buy", "split")] + _new_setups(latest))
    kinds = {a["kind"] for a in alerts}
    title = ("Stop reached" if "stop" in kinds else "Market direction changed" if "market" in kinds
             else "Check a stop" if "split" in kinds and not kinds & {"buy", "setup"} else "Buy point reached")
    lines = [a["text"] for a in alerts]
    if alerts:
        lines.append(f"{MARKETS[market].name} close of {latest['asOf']}, real but delayed prices. "
                     "No order was placed; you decide.")
    return {"demo": bool(latest.get("demo")), "title": title, "message": "\n".join(lines), "alerts": alerts}


class AlertNotSent(RuntimeError):
    pass


def _telegram(method: str, body: dict, tries: int = 3, wait: float = 3) -> dict | list:
    """Call the Telegram bot API. The token is part of the address, so no address may reach an error text."""
    import requests

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise AlertNotSent("TELEGRAM_BOT_TOKEN is not set")
    problem = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(wait * attempt)
        try:
            r = requests.post(f"{TELEGRAM_URL}/bot{token}/{method}", json=body, timeout=20)
        except requests.RequestException as e:
            problem = type(e).__name__
            continue
        try:
            answer = r.json()
        except ValueError:
            answer = {}
        if r.ok and answer.get("ok"):
            return answer["result"]
        problem = f"HTTP {r.status_code} {answer.get('description', '')}".strip()
        if r.status_code < 500 and r.status_code != 429:
            break
    # from None: the original error would carry the address, and so the token, into a traceback
    raise AlertNotSent(f"Telegram did not accept the request ({problem})") from None


def send(title: str, message: str, chat_file: Path, tries: int = 3, wait: float = 3) -> None:
    """Send one message to the chat saved in chat_file. Raises AlertNotSent if it fails."""
    chat = Path(chat_file).read_text().strip()
    if not chat:
        raise AlertNotSent("the chat file is empty")
    text = f"{title}\n\n{message}"
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT].rsplit("\n", 1)[0] + "\nMore in the tracker."
    _telegram("sendMessage", {"chat_id": chat, "text": f"{text}\n\n{TRACKER_URL}",
                              "link_preview_options": {"is_disabled": True}}, tries, wait)


def find_chat(chat_file: Path) -> str:
    """Save the chat of the one person who wrote to the bot in the last 24 hours."""
    people = {}
    for u in _telegram("getUpdates", {"allowed_updates": ["message"]}):
        chat = u.get("message", {}).get("chat", {})
        if chat.get("type") == "private":
            people[str(chat["id"])] = chat.get("first_name", "?")
    if not people:
        raise AlertNotSent("nobody has written to the bot in the last 24 hours; send it any message first")
    if len(people) > 1:
        raise AlertNotSent(f"more than one person wrote to the bot ({', '.join(people.values())}); nothing was saved")
    (chat, name), = people.items()
    Path(chat_file).parent.mkdir(parents=True, exist_ok=True)
    Path(chat_file).write_text(chat)
    return name


def send_run(out: Path, chat_file: Path) -> str:
    """Send the alerts of the daily run in `out`, if it has any. Returns one line on what happened."""
    a = json.loads((Path(out) / "alerts.json").read_text())
    if not a["alerts"]:
        return "No alerts today, so nothing was sent."
    if a["demo"]:
        return "Demo data: alerts are never sent."
    send(a["title"], a["message"], chat_file)
    return f"Sent {len(a['alerts'])} alert(s) to the phone."
