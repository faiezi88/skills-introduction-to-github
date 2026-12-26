"""Phone alerts: what changed since the last daily run that is worth a message.

`find_alerts` compares the documents of a daily run with the ones stored before it, so each event is
sent once: a stock reached its buy point or stop, or a market changed direction. It uses closing
prices from the free, delayed feeds, not live ones. `send` delivers one message through ntfy.sh.

Anyone who knows the ntfy topic can read the messages, so treat it like a password: it is read from
a file outside this public repository and never printed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .config import MARKETS
from .daily import BREAKOUT_VOLUME, tracked
from .trading.risk import market_of

NTFY_URL = "https://ntfy.sh/"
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
        key = f"stop:{mode}:{stop:g}"
        if close <= stop:
            active.add(key)
            if key not in already:
                label = "" if mode == "manual" else "paper trade, "
                out.append({"kind": "stop", "text": f"STOP {name}: {label}closed at {_price(close)}, at or below "
                                                    f"your stop of {_price(stop)}. The rule is to sell."})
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
    """{"demo", "title", "priority", "message", "alerts"} for one run. Also marks the stock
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
              + [a for a in stocks if a["kind"] == "buy"] + _new_setups(latest))
    kinds = {a["kind"] for a in alerts}
    title = ("Stop reached" if "stop" in kinds else "Market direction changed" if "market" in kinds
             else "Buy point reached")
    lines = [a["text"] for a in alerts]
    if alerts:
        lines.append(f"{MARKETS[market].name} close of {latest['asOf']}, real but delayed prices. "
                     "No order was placed; you decide.")
    return {"demo": bool(latest.get("demo")), "title": title, "priority": 5 if "stop" in kinds else 4,
            "message": "\n".join(lines), "alerts": alerts}


class AlertNotSent(RuntimeError):
    pass


def send(title: str, message: str, topic_file: Path, priority: int = 4, tries: int = 3, wait: float = 3) -> None:
    """Send one notification. Raises AlertNotSent, without the topic in the text, if it fails."""
    import requests

    topic = Path(topic_file).read_text().strip()
    if not topic:
        raise AlertNotSent("the topic file is empty")
    # The topic goes in the body, not the address, so it can't leak through logs or error texts.
    body = {"topic": topic, "title": title, "message": message, "priority": priority, "click": TRACKER_URL}
    problem = ""
    for attempt in range(tries):
        if attempt:
            time.sleep(wait * attempt)
        try:
            r = requests.post(NTFY_URL, json=body, timeout=20)
        except requests.RequestException as e:
            problem = type(e).__name__
            continue
        if r.ok:
            return
        problem = f"HTTP {r.status_code}"
        if r.status_code < 500 and r.status_code != 429:
            break
    raise AlertNotSent(f"ntfy.sh did not accept the message ({problem})")


def send_run(out: Path, topic_file: Path) -> str:
    """Send the alerts of the daily run in `out`, if it has any. Returns one line on what happened."""
    a = json.loads((Path(out) / "alerts.json").read_text())
    if not a["alerts"]:
        return "No alerts today, so nothing was sent."
    if a["demo"]:
        return "Demo data: alerts are never sent."
    send(a["title"], a["message"], topic_file, a["priority"])
    return f"Sent {len(a['alerts'])} alert(s) to the phone."
