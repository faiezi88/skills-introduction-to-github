"""Phone alerts: what changed since the last daily run that is worth a message.

`find_alerts` compares the documents of a daily run with the ones stored before it, so each event is
sent once: a stock reached or came near its buy point, stop or target, or a market changed direction. It uses closing
prices from the free, delayed feeds, not live ones. `send_run` delivers one message per run through a Telegram
bot: the alerts, if there are any, followed by the summary of `outlook.py`.

Whoever has the bot token can write as the bot, so it is read from the environment variable
TELEGRAM_BOT_TOKEN, never committed to this public repository and never printed.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .config import MARKETS, SETTINGS
from .daily import BREAKOUT_VOLUME, at_or_above, at_or_below, stored_splits, tracked
from .links import tradingview_url
from .strategy.proposals import round_tick, too_far_above
from .trading.risk import market_of

TELEGRAM_URL = "https://api.telegram.org"
MAX_TEXT = 3900       # Telegram allows 4096 characters, and the tracker link still has to fit
MAX_PAGE = 3800       # of that, the text below the title
TRACKER_URL = "https://claude.ai/artifact/PAr1d7sg7cDxmRwKAgetJr"
MAX_CHASE = 0.05      # O'Neil: don't buy more than 5% above the buy point
RESET_GAP = 0.03      # move this far back before the same level can alert again
NEAR = 0.02           # this close to a level is worth a heads-up (at least one price step on Bursa)
PROFIT = 0.20         # the guide's point to consider taking some profit, for a position without a target
CRASH = -0.25         # one-day fall that may be a split or bonus issue the source has not listed yet
MAX_SETUPS = 5        # new bot setups named in one message
# Alerts about stocks you hold, most urgent first, with the title each gives the message.
URGENT = {"stop": "Stop reached", "loss": "Loss limit passed", "unchecked": "Stop could not be checked",
          "split": "Share split or bonus issue"}
# The other alerts, in the order of the message.
TITLES = URGENT | {"near-stop": "Near your stop", "near-loss": "Near your loss limit", "target": "Target reached", "market": "Market direction changed",
                   "buy": "Buy point reached", "near-target": "Near your target", "near-buy": "Near your buy point",
                   "setup": "Buy point reached"}
INDEX_NAMES = {"bursa": "Bursa (KLCI)", "us": "US (S&P 500)", "crypto": "Bitcoin",
               "us:^IXIC": "US (Nasdaq)"}


def _price(x: float) -> str:
    if x >= 1000:
        return f"{x:,.0f}"
    return f"{x:.2f}" if x >= 10 else f"{x:.3f}"


def label(mode: str) -> str:
    return "" if mode == "manual" else "paper trade, "


def with_links(text: str, symbols: list[str]) -> str:
    """The alert, with the TradingView page of each stock on a line of its own."""
    return "\n".join([text, *[u for s in symbols if (u := tradingview_url(s))]])


def sell_advice(change: float | None) -> str:
    if change is not None and change <= CRASH:
        return (f"It fell {-change:.0%} in one day, which can be a bonus issue or split. Check that first; "
                "if it is a real fall, the rule is to sell.")
    return "The rule is to sell."


def loss_alert(name: str, mode: str, verb: str, price: float, avg: float, change: float | None) -> str | None:
    """A position without a stop has lost more than the rules allow."""
    if not at_or_below(price, avg * (1 - SETTINGS.max_stop_pct)):
        return None
    return (f"NO STOP {name}: {label(mode)}{verb} {_price(price)}, {1 - price / avg:.0%} below your cost, and no stop "
            f"is set. Your rules allow a loss of at most {SETTINGS.max_stop_pct:.0%}. {sell_advice(change)}")


def _step(level: float, market: str) -> float:
    """One Bursa price step. Below about RM0.25 a step is more than 2%, so "near" must be at least one step."""
    return round_tick(level + 1e-4, market, up=True) - round_tick(level, market, up=False) if market == "bursa" else 0.0


def _gap(price: float, level: float) -> str:
    gap = abs(price / level - 1)
    return "just" if gap < 0.001 else f"{gap:.1%}"


def level_alerts(name: str, market: str, held: dict, decision: dict, price: float, already: set[str], closed: bool,
                 market_status: str | None) -> tuple[set[str], list[dict]]:
    """Heads-ups near a stop, target or buy point, and targets that are reached: (active keys, new alerts with "key").
    A key stays active until the price has moved well away, so a price that hovers alerts once. Stops and buy points
    that are reached are reported by the callers. `closed`: the price is a close, not one during trading."""
    active, out = set(), []
    now = f"{'closed at' if closed else 'now'} {_price(price)}"

    def level(key: str, kind: str, text: str, hit: bool, still: bool, quiet: bool = False) -> None:
        if hit or (still and key in already):
            active.add(key)
        if hit and not quiet and key not in already:
            out.append({"key": key, "kind": kind, "text": text})

    def bands(x: float) -> tuple[float, float]:
        """How close is near, and how far away the same level can alert again."""
        step = _step(x, market)
        near = max(x * NEAR, step)
        return near, near + max(x * RESET_GAP, step)

    for mode, p in held.items():
        who, avg, stop, target = label(mode), p["avg_cost"], p.get("stop"), p.get("target")
        low, high = stop or avg * (1 - SETTINGS.max_stop_pct), target or avg * (1 + PROFIT)
        if low <= 0 or high <= 0:          # a damaged entry must not stop the other alerts
            continue
        stopped = at_or_below(price, low)

        near, reset = bands(low)
        # Without a stop or target the level follows the average cost, so the key must not hold it.
        if stop:
            key, kind, hit_key = f"near-stop:{mode}:{stop:g}", "near-stop", f"stop:{mode}:{stop:g}"
            text = (f"NEAR STOP {name}: {who}{now}, {_gap(price, low)} above your stop of {_price(low)}. ")
            if closed:
                text += "The close gives no sell signal."
                text += " If the price touched the stop during the day, your broker may already have sold." if mode == "manual" else ""
            else:
                text += "No sell signal at this price."
                text += " Check that the stop order is at your broker." if mode == "manual" else ""
        else:
            key, kind, hit_key = f"near-loss:{mode}", "near-loss", f"loss:{mode}"
            text = (f"NEAR LOSS LIMIT {name}: {who}{now}, {_gap(price, low)} above {_price(low)}, which is "
                    f"{SETTINGS.max_stop_pct:.0%} below your cost. No stop is set, so decide now where you would sell.")
        level(key, kind, text, at_or_below(price, low + near), price <= low + reset, quiet=stopped or hit_key in already)

        near, reset = bands(high)
        goal = f"your target of {_price(high)}" if target else f"{_price(high)}, which is {PROFIT:.0%} above your cost"
        none = "" if target else " No target is set."
        end = f":{target:g}" if target else ""
        reached, key = at_or_above(price, high), f"target:{mode}{end}"
        advice = "Consider taking some profit; how much is your call." if price > avg else \
            "That is not above your cost, so check if this target is still right."
        level(key, "target", f"TARGET {name}: {who}{now}, at or above {goal}.{none} {advice}", reached,
              price >= high - (reset - near), quiet=stopped)
        level(f"near-target:{mode}{end}", "near-target",
              f"NEAR TARGET {name}: {who}{now}, {_gap(price, high)} below {goal}.{none} Plan how much you would sell.",
              at_or_above(price, high - near), price >= high - reset, quiet=stopped or reached or key in already)

    entry = decision.get("entry")
    if not held and entry and decision.get("action") in ("buy", "watch"):
        near, reset = bands(entry)
        wait = ("This market is in a correction, so the rules say wait." if market_status == "Correction" else
                "Not a buy yet: the rules wait for the buy point, on strong volume.")
        level(f"near-buy:{entry:g}", "near-buy",
              f"NEAR BUY POINT {name}: {now}, {_gap(price, entry)} below your buy point of {_price(entry)}. {wait}",
              at_or_above(price, entry - near), price >= entry - reset,
              quiet=at_or_above(price, entry) or f"buy:{entry:g}" in already)
    return active, out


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


def _stock_alerts(doc: dict, followed: dict, before: dict, market_status: str | None,
                  as_of: str | None = None) -> list[dict]:
    """Alerts for one followed stock. Records the levels already reported in doc["alerted"]."""
    already = set(before.get("alerted") or [])
    close = doc.get("close")
    name, active, out = f"{doc['name']} ({doc['symbol']})", set(), []
    held = {mode: followed[mode] for mode in ("manual", "paper") if followed.get(mode)}

    last = doc.get("asOf")
    if held and (close is None or (as_of and last and last < as_of)):
        active.add("noprice")
        if "noprice" not in already:
            have = f"The last one is {_price(close)} from {last}. " if close is not None else ""
            out.append({"kind": "unchecked", "text": f"NOT CHECKED {name}: no price came for {as_of or 'today'}, so "
                                                     f"your stop could not be checked. {have}Look at it at your broker."})
    if close is None:                      # keep what was reported
        doc["alerted"] = sorted(already | active)
        return out

    for x in followed.get("splits") or []:
        key = f"split:{x['date']}"
        active.add(key)
        if key not in already:
            levels = [f"{label(m)}stop {_price(p['stop'])}" for m, p in held.items() if p.get("stop")]
            entry = (followed.get("decision") or {}).get("entry")
            if not held and entry:
                levels = [f"buy point {_price(entry)}"]
            now = f" In the tracker this is now: {', '.join(levels)}." if levels else ""
            check = " Check your shares and change any stop order at your broker." if "manual" in held else ""
            out.append({"kind": "split", "text": f"SPLIT OR BONUS ISSUE {name}: 1 share became {x['ratio']:.4g} on "
                                                 f"{x['date']}.{now}{check}"})
    for mode, position in held.items():
        stop = position.get("stop")
        if not stop:
            key, avg = f"loss:{mode}", position["avg_cost"]
            text = loss_alert(name, mode, "closed at", close, avg, doc.get("change"))
            if text:
                active.add(key)
                if key not in already:
                    out.append({"kind": "loss", "text": text})
            elif key in already and close <= avg * (1 - SETTINGS.max_stop_pct) * (1 + RESET_GAP):
                active.add(key)
            continue
        key = f"stop:{mode}:{stop:g}"
        if at_or_below(close, stop):
            active.add(key)
            if key not in already:
                out.append({"kind": "stop", "text": f"STOP {name}: {label(mode)}closed at {_price(close)}, at or below "
                                                    f"your stop of {_price(stop)}. {sell_advice(doc.get('change'))}"})
        elif key in already and close <= stop * (1 + RESET_GAP):
            active.add(key)

    decision = followed.get("decision") or {}
    entry = decision.get("entry")
    if not held and entry and decision.get("action") in ("buy", "watch"):
        key = f"buy:{entry:g}"
        if at_or_above(close, entry):
            active.add(key)
            if key not in already:
                volume = doc.get("volRatio")
                if close > entry * (1 + MAX_CHASE):
                    advice = f"Already {close / entry - 1:.0%} above it, so the rule is not to chase."
                elif market_of(doc["symbol"]) != "crypto" and too_far_above(close, doc.get("ma50")):
                    advice = f"It is {too_far_above(close, doc['ma50'])}, so the rule is not to chase."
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
    if "noprice" in active:                # an old close says nothing about today, so keep what was reported
        doc["alerted"] = sorted(active | {k for k in already if k.startswith(("near-", "target:"))})
        return out
    near, heads_up = level_alerts(name, market_of(doc["symbol"]), held, decision, close, already, True, market_status)
    doc["alerted"] = sorted(active | near)
    return out + [{"kind": a["kind"], "text": a["text"]} for a in heads_up]


def _new_setups(latest: dict) -> list[dict]:
    hits = latest.get("reached") or []
    if not hits:
        return []
    named = ", ".join(f"{h['symbol']} {_price(h['close'])} (buy point {_price(h['entry'])})" for h in hits[:MAX_SETUPS])
    more = f" and {len(hits) - MAX_SETUPS} more in the tracker" if len(hits) > MAX_SETUPS else ""
    return [{"kind": "setup", "symbols": [h["symbol"] for h in hits[:MAX_SETUPS]], "text": f"Bot setups that broke out on strong volume: {named}{more}."}]


def find_alerts(docs: dict[str, dict], state: dict, market: str) -> dict:
    """{"demo", "title", "message", "alerts"} for one run. Also marks the stock
    documents with the levels already reported, so the next run stays quiet about them."""
    fresh = {d["symbol"]: d["splits"] for p, d in docs.items() if p.startswith("stocks/") and d.get("splits")}
    follow = tracked(state, stored_splits(state) | fresh)
    markets = docs["latest/overview"]["markets"]
    stocks = []
    for path, doc in docs.items():
        if path.startswith("stocks/"):
            before = state["stocks"].get(path.split("/", 1)[1], {}).get("data", {})
            status = markets.get(market_of(doc["symbol"]), {}).get("status")
            as_of = None if market_of(doc["symbol"]) == "crypto" else docs[f"latest/{market}"]["asOf"]
            stocks += [{**a, "symbols": [doc["symbol"]]}
                       for a in _stock_alerts(doc, follow.get(doc["symbol"], {}), before, status, as_of)]
    latest = docs[f"latest/{market}"]
    order = list(TITLES)
    alerts = sorted([*stocks, *_market_changes(docs, state), *_new_setups(latest)], key=lambda a: order.index(a["kind"]))
    title = TITLES[alerts[0]["kind"]] if alerts else ""
    lines = [with_links(a["text"], a.get("symbols", [])) for a in alerts]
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


def _pages(text: str) -> list[str]:
    """Split a text at line ends into parts that fit one message each, so no alert is cut."""
    pages = [""]
    for line in text.split("\n"):
        if pages[-1] and len(pages[-1]) + len(line) > MAX_PAGE:
            pages.append("")
        pages[-1] += line + "\n"
    return [p.strip() for p in pages]


def send_run(out: Path, chat_file: Path) -> str:
    """Send the daily run in `out`: its alerts first, then the summary, in one message when it fits. Returns one line
    on what happened."""
    a = json.loads((Path(out) / "alerts.json").read_text())
    if a["demo"]:
        return "Demo data: nothing is ever sent."
    title, text = a["summary"]["title"], a["summary"]["message"]
    if not a["alerts"]:
        messages = [(title, text)]
    elif len(both := f"{a['message']}\n\n{title}\n{text}") <= MAX_PAGE:
        messages = [(a["title"], both)]
    else:
        messages = [(a["title"], page) for page in _pages(a["message"])] + [(title, text)]
    for m in messages:
        send(*m, chat_file)
    return f"Sent {len(a['alerts'])} alert(s) and the summary to the phone."
