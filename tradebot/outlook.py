"""The summary sent to the phone after every market close: what happened, what is coming, and what to look at.

It only restates the documents of the daily run, the event calendar and the market holidays. The odds come from
`forecast.py` when that module is there; they are saved with the other predictions, so they can be checked later.
"""

from __future__ import annotations

import csv
import logging
from datetime import date, datetime, time, timedelta

import pandas as pd

from .config import DATA_DIR, MARKETS, TIMEZONES
from .daily import at_or_below, tracked
from .links import tradingview_url
from .sentiment.macro import MYT, upcoming
from .trading.risk import market_of

log = logging.getLogger(__name__)
HOLIDAYS = DATA_DIR / "holidays.csv"
MAX_STOCKS = 5        # stocks named, each with a link
MAX_EVENTS = 5
DAYS_AHEAD = 7
CLOSES = {"bursa": time(17, 0), "us": time(16, 0)}     # in the market's own time
NAMES = {"bursa": "KLCI", "us": "S&P 500", "us:^IXIC": "Nasdaq", "crypto": "Bitcoin"}
MEANING = {
    "Confirmed Uptrend": "the rules allow new buys",
    "Uptrend Under Pressure": "the rules say be careful and buy smaller",
    "Correction": "the rules say no new buys, only watch",
}
# How the rules did on past prices; the same figures as in the tracker's guide.
TESTED = {
    "bursa": "In the 2016-2026 test the Bursa rules made about 1.7% a year, no better than a KLCI fund.",
    "us": "In the 2017-2026 test the US rules lost about 2.9% a year while an S&P 500 fund gained 13.8% a year.",
}


def holidays(market: str) -> dict[str, str]:
    """{date: name} of the days a market is expected to be closed, weekends left out."""
    try:
        with open(HOLIDAYS, newline="") as f:
            return {r["date"]: r["name"] for r in csv.DictReader(f) if r["market"] == market}
    except OSError as e:
        log.warning("holiday list not available: %s", e)
        return {}


def next_session(market: str, after: str) -> date:
    closed, day = holidays(market), date.fromisoformat(after) + timedelta(days=1)
    while day.weekday() >= 5 or day.isoformat() in closed:
        day += timedelta(days=1)
    return day


def last_finished(market: str, now: datetime) -> str:
    """The newest session that has already closed, whether or not its prices have arrived."""
    local = pd.Timestamp(now).tz_convert(TIMEZONES[market])
    closed, day = holidays(market), local.date()
    if local.time() < CLOSES[market]:
        day -= timedelta(days=1)
    while day.weekday() >= 5 or day.isoformat() in closed:
        day -= timedelta(days=1)
    return day.isoformat()


def _day(d: date | str) -> str:
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return f"{d:%a} {d.day} {d:%b}"


def _level(x: float) -> str:
    return f"{x:,.0f}" if x >= 1000 else f"{x:.2f}" if x >= 10 else f"{x:.3f}"


def _index_line(key: str, m: dict, chart: dict | None, as_of: str) -> str | None:
    """One line on an index or Bitcoin: level, change on the day, direction and what the rules make of it."""
    status = m.get("status")
    close = [x for x in (chart or {}).get("close") or [] if x is not None]
    if close and key == "crypto":      # the price now, not a close, so it has no change on the day
        text = f"{NAMES[key]} RM{_level(close[-1])} now"
    elif close:
        last = chart["dates"][-1]
        change = f" ({close[-1] / close[-2] - 1:+.1%})" if len(close) > 1 else ""
        text = f"{NAMES[key]} {_level(close[-1])}{change}" + (f", price from {_day(last)}" if last != as_of else "")
    elif m.get("close"):
        text = f"{NAMES[key]} {_level(m['close'])}"
    else:
        return None
    if ":" in key:                     # a second index does not decide what the rules allow
        return f"{text}: {status}." + (" That is a reason for more care." if status == "Correction" else "")
    return f"{text}: {status}, {MEANING[status]}." if status in MEANING else f"{text}."


def _average_line(name: str, chart: dict | None, m: dict) -> str | None:
    """How far the index is from its 50-day average, the first line the rules look at."""
    close = [x for x in (chart or {}).get("close") or [] if x is not None]
    if len(close) < 50:
        return None
    average = sum(close[-50:]) / 50
    gap = close[-1] / average - 1
    side = "above" if gap >= 0 else "below"
    if m.get("above_200") is None:
        long = ""
    else:
        long = f", and {'above' if m['above_200'] else 'below'} its 200-day average"
    return f"Level to watch: {name} {_level(average)}, its 50-day average. The index is {abs(gap):.1%} {side} it{long}."


def _stock_line(p: dict) -> str:
    close, entry = p["close"], p["entry"]
    if "correction" in p["action"].lower():
        advice = f"Only watch, buy point {_level(entry)}"
    elif p["action"].startswith("EXTENDED"):
        advice = f"Too far above its average price, so don't chase. Buy point {_level(entry)}"
    elif at_or_below(entry, close):
        advice = f"It is {close / entry - 1:.1%} past its buy point of {_level(entry)}"
    else:
        advice = f"Wait for {_level(entry)} ({entry / close - 1:.1%} higher)"
    new = "NEW. " if p.get("isNew") else ""
    shariah = f" Shariah: {p['shariah']}." if p.get("shariah") in ("yes", "no") else ""
    link = tradingview_url(p["symbol"])
    return (f"• {p['name']} ({p['symbol']}): {new}Close {_level(close)}. {advice}, stop {_level(p['stop'])}.{shariah}"
            + (f"\n{link}" if link else ""))


def _stock_lines(rows: list[dict]) -> list[str]:
    """The first MAX_STOCKS rows; one with a missing number is left out instead of stopping the message."""
    lines = []
    for p in rows:
        try:
            lines.append(_stock_line(p))
        except (TypeError, KeyError, AttributeError, ZeroDivisionError) as e:
            log.warning("no line for %s: %s", p.get("symbol"), type(e).__name__)
        if len(lines) == MAX_STOCKS:
            break
    return lines


def _held_lines(docs: dict, state: dict, market: str) -> list[str]:
    """One line for every position, real and paper, the ones that need a look first."""
    found, as_of = [], docs[f"latest/{market}"]["asOf"]
    stocks = {d["symbol"]: d for p, d in docs.items() if p.startswith("stocks/")}
    for symbol, t in tracked(state).items():
        doc, coin = stocks.get(symbol), market_of(symbol) == "crypto"
        if doc is None or not (coin or market_of(symbol) == market):
            continue
        for mode in ("manual", "paper"):
            if not t.get(mode):
                continue
            close, stop, old = doc.get("close"), t[mode].get("stop"), doc.get("asOf")
            name = f"• {doc['name']} ({symbol}): {'' if mode == 'manual' else 'paper trade, '}"
            if close is None:
                rank, text = 1, "no price today, so the stop was not checked. Look at it at your broker."
            elif not coin and old and old < as_of:
                rank, text = 1, f"last price {_level(close)} is from {_day(old)}, so the stop was not checked for this close."
            else:
                change = f" ({doc['change']:+.1%})" if doc.get("change") is not None and not coin else ""
                if not stop:
                    rank, gap = 2, "no stop set"
                elif at_or_below(close, stop):
                    rank, gap = 0, f"at or below your stop of {_level(stop)}. The rule is to sell"
                else:
                    rank, gap = 3 + close / stop, f"{close / stop - 1:.1%} above your stop"
                text = f"{_level(close)}{change}, {gap}."
            link = tradingview_url(symbol)
            usd = " (in US dollars)" if coin else ""
            found.append((rank, name + text + (f"\n{link}{usd}" if link else "")))
    return [line for _, line in sorted(found, key=lambda x: x[0])]


def _odds_line(call: dict) -> str:
    when = "next session" if call["horizon"] == 1 else f"in {call['horizon']} sessions"
    # Every past day counts as a case, and they overlap, so the number is not strong evidence.
    cases = f", from {call['cases']:,} past days" if call.get("cases") else ""
    return (f"• {NAMES[call['market']]} {when}: {call['p']:.0%} chance of a higher close, 8 times in 10 between "
            f"{_level(call['low'])} and {_level(call['high'])}{cases}.")


def market_calls(market: str, made: str) -> list[dict]:
    """Odds for the market's index over 1 and 5 sessions. Empty when the forecast code or its data is missing."""
    try:
        from .forecast import market_call
    except ImportError:
        return []
    from .data.providers import get_provider

    symbol = MARKETS[market].index_symbol
    try:
        df = get_provider("stock").history(symbol)
        if not len(df) or df.index[-1].date().isoformat() != made:   # never predict from an older close
            return []
        calls = [market_call(df, market, symbol, made, horizon=h) for h in (1, 5)]
    except Exception as e:   # the summary must go out even when the odds fail
        log.warning("no odds for %s: %s", symbol, type(e).__name__)
        return []
    return [c for c in calls if c]


def _ahead(market: str, as_of: str, now: datetime) -> list[str]:
    """The next session, then closed days and events of the coming week in order of date."""
    base = max(as_of, last_finished(market, now))      # a late run must not announce days that are over
    last = (date.fromisoformat(base) + timedelta(days=DAYS_AHEAD)).isoformat()
    today = now.astimezone(MYT).date().isoformat()
    dated, notes = [], []
    for m in ("bursa", "us"):
        days = holidays(m)
        if not days or max(days)[:4] < last[:4]:
            notes.append(f"• The holiday list for {MARKETS[m].name} has run out, so check if it is open.")
        dated += [(d, "", f"• {_day(d)}: {MARKETS[m].name} should be closed ({name}).")
                  for d, name in days.items() if max(base, today) <= d <= last and d != base]
    events = upcoming(base, market, DAYS_AHEAD, now)
    if events is None:
        notes.append("• The event calendar could not be read, so other dates may be missing.")
    elif not events:
        notes.append(f"• No big scheduled event in the calendar until {_day(last)}.")
    for e in (events or [])[:MAX_EVENTS]:
        clock = f" {e['time_myt']} Malaysia time" if e["time_myt"] else ""
        dated.append((e["date"], e["time_myt"], f"• {_day(e['date'])}{clock}: {e['event']}. {e['why']}."))
    return [f"• Next session: {_day(next_session(market, base))}.", *[text for *_, text in sorted(dated)], *notes]


def closed_line(docs: dict, market: str, now: datetime) -> str | None:
    """One line when there is no new session to report: a holiday, or prices that are late. None otherwise, also when
    the run of a session is only repeated."""
    d = docs[f"latest/{market}"]
    if d.get("newSession", True):
        return None
    due, today = last_finished(market, now), pd.Timestamp(now).tz_convert(TIMEZONES[market]).date().isoformat()
    name = holidays(market).get(today)
    if d["asOf"] < due:
        why, after = f"The prices of {_day(due)} are late, so no stop was checked for that day", due
    elif name:
        why, after = f"The market was closed ({name})", today
    else:
        return None
    return (f"{MARKETS[market].name}: no new closing prices since {_day(d['asOf'])}. {why}. Next session: "
            f"{_day(next_session(market, after))}.")


def summary_message(docs: dict, state: dict, market: str, calls: list[dict] = (), now: datetime | None = None) -> dict:
    """{"title", "message"} for the phone."""
    now = now or datetime.now(MYT)
    d, overview = docs[f"latest/{market}"], docs["latest/overview"]
    as_of, markets, charts = d["asOf"], overview["markets"], overview.get("charts", {})
    closed = closed_line(docs, market, now)
    if closed:
        return {"title": f"{MARKETS[market].name}: no new session", "message": closed}

    keys = [market] + [k for k in markets if k.startswith(f"{market}:")] + ["crypto"]
    parts = ["\n".join(x for k in keys if (x := _index_line(k, markets.get(k, {}), charts.get(k), as_of)))]

    held = _held_lines(docs, state, market)
    if held:
        more = f"\nand {len(held) - MAX_STOCKS} more in the tracker" if len(held) > MAX_STOCKS else ""
        parts.append("YOUR STOCKS\n" + "\n".join(held[:MAX_STOCKS]) + more)

    # Rows come sorted by action, then score. Buy setups first, new ones before old ones.
    rows = sorted((p for p in d["proposals"] if p.get("action")), key=lambda p: (p["action"] != "BUY SETUP", not p.get("isNew")))
    new = sum(1 for p in rows if p.get("isNew"))
    count = (f"{d['found']} stocks pass the screen. "
             + (f"{new} of the best {len(rows)} are new since last time." if new else "Nothing new at the top since last time.")
             if rows else "No stock passes the screen.")
    unknown = ["Shariah status is not known for the stocks without a remark."] \
        if any(p.get("shariah") not in ("yes", "no") for p in rows[:MAX_STOCKS]) else []
    parts.append("\n".join([f"STOCKS TO WATCH\n{count}", *_stock_lines(rows), *unknown]))

    ahead = _ahead(market, as_of, now)
    level = _average_line(NAMES[market], charts.get(market), markets.get(market, {}))
    parts.append("\n".join(["COMING UP", *ahead, *([f"• {level}"] if level else [])]))
    if calls:
        parts.append("\n".join(["OUTLOOK (saved, and checked later)", *[_odds_line(c) for c in calls],
                                "This is how often it rose in the past, not a signal from today's chart. Not a reason to trade."]))
    parts.append(f"Real but delayed prices. {TESTED[market]} No order was placed; you decide.")
    return {"title": f"{MARKETS[market].name} close, {_day(as_of)}", "message": "\n\n".join(parts)}
