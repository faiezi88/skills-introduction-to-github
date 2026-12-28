"""The summary sent to the phone after every market close: what happened, what is coming, and what to look at.

It only restates the documents of the daily run, the event calendar and the market holidays. The odds come from
`forecast.py` when that module is there; they are saved with the other predictions, so they can be checked later.
"""

from __future__ import annotations

import csv
import logging
from datetime import date, datetime, timedelta

import pandas as pd

from .config import DATA_DIR, MARKETS, TIMEZONES
from .daily import tracked
from .links import tradingview_url
from .sentiment.macro import MYT, upcoming
from .trading.risk import market_of

log = logging.getLogger(__name__)
HOLIDAYS = DATA_DIR / "holidays.csv"
MAX_STOCKS = 5        # stocks named, each with a link
MAX_EVENTS = 5
DAYS_AHEAD = 7
NAMES = {"bursa": "KLCI", "us": "S&P 500", "us:^IXIC": "Nasdaq", "crypto": "Bitcoin"}
MEANING = {
    "Confirmed Uptrend": "the rules allow new buys",
    "Uptrend Under Pressure": "the rules say be careful and buy smaller",
    "Correction": "the rules say no new buys, only watch",
}
# How the rules did on past prices; the same figures as in the tracker's guide.
TESTED = {
    "bursa": "In the 2016-2026 test the Bursa rules made about 1.7% a year, no better than a KLCI fund.",
    "us": "In the 2017-2026 test the US rules lost about 2.9% a year while an S&P 500 fund gained 13.8%.",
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


def _day(d: date | str) -> str:
    d = date.fromisoformat(d) if isinstance(d, str) else d
    return f"{d:%a} {d.day} {d:%b}"


def _level(x: float) -> str:
    return f"{x:,.0f}" if x >= 1000 else f"{x:.2f}" if x >= 10 else f"{x:.3f}"


def _index_line(key: str, m: dict, chart: dict | None, as_of: str) -> str | None:
    """One line on an index or Bitcoin: level, change on the day, direction and what the rules make of it."""
    status = m.get("status")
    if chart and chart.get("close"):
        close, last = chart["close"], chart["dates"][-1]
        change = f" ({close[-1] / close[-2] - 1:+.1%})" if len(close) > 1 else ""
        old = f", price from {_day(last)}" if key != "crypto" and last != as_of else ""
        text = f"{NAMES[key]} {'RM' if key == 'crypto' else ''}{_level(close[-1])}{change}{old}"
    elif m.get("close"):
        text = f"{NAMES[key]} {_level(m['close'])}"
    else:
        return None
    return f"{text}: {status}, {MEANING[status]}." if status in MEANING else f"{text}."


def _average_line(name: str, chart: dict | None, m: dict) -> str | None:
    """How far the index is from its 50-day average, the first line the rules look at."""
    close = (chart or {}).get("close") or []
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
    tag = "NEW, " if p.get("isNew") else ""
    shariah = {"yes": "Shariah: yes", "no": "Shariah: no"}.get(p.get("shariah"), "Shariah: not known")
    link = tradingview_url(p["symbol"])
    return (f"• {p['name']} ({p['symbol']}): {tag}{p['action'].lower()}. Close {_level(p['close'])}, buy point "
            f"{_level(p['entry'])}, stop {_level(p['stop'])}. {shariah}." + (f"\n{link}" if link else ""))


def _held_lines(docs: dict, state: dict, market: str) -> list[str]:
    lines = []
    for symbol, t in tracked(state).items():
        held = t.get("manual") or t.get("paper")
        doc = next((d for p, d in docs.items() if p.startswith("stocks/") and d["symbol"] == symbol), None)
        if not held or doc is None or market_of(symbol) not in (market, "crypto"):
            continue
        if doc.get("close") is None:
            lines.append(f"• {doc['name']} ({symbol}): no price today, so look at it at your broker.")
            continue
        change = f" ({doc['change']:+.1%})" if doc.get("change") is not None else ""
        stop = held.get("stop")
        gap = f", {doc['close'] / stop - 1:.1%} above your stop" if stop and doc["close"] > stop else \
            ", at or below your stop" if stop else ", no stop set"
        paper = "" if t.get("manual") else "paper trade, "
        link = tradingview_url(symbol)
        lines.append(f"• {doc['name']} ({symbol}): {paper}{_level(doc['close'])}{change}{gap}." + (f"\n{link}" if link else ""))
    return lines


def _odds_line(call: dict) -> str:
    when = "next session" if call["horizon"] == 1 else f"in {call['horizon']} sessions"
    cases = f", from {call['cases']:,} past cases" if call.get("cases") else ""
    return (f"• {NAMES[call['market']]} {when}: {call['p']:.0%} chance of a higher close, likely between "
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
    session = next_session(market, as_of)
    lines = [f"• Next session: {_day(session)}."]
    last = date.fromisoformat(as_of) + timedelta(days=DAYS_AHEAD)
    for m in ("bursa", "us"):
        lines += [f"• {_day(d)}: {MARKETS[m].name} should be closed ({name})."
                  for d, name in sorted(holidays(m).items()) if as_of < d <= last.isoformat()]
    events = upcoming(as_of, market, DAYS_AHEAD, now)
    if events is None:
        lines.append("• The event calendar could not be read, so other dates may be missing.")
    elif not events:
        lines.append(f"• No big scheduled event in the calendar until {_day(last)}.")
    for e in (events or [])[:MAX_EVENTS]:
        clock = f" {e['time_myt']} Malaysia time" if e["time_myt"] else ""
        lines.append(f"• {_day(e['date'])}{clock}: {e['event']}. {e['why']}.")
    return lines


def closed_line(docs: dict, market: str, now: datetime) -> str | None:
    """One line when the run found no new session. None when there is one, or when today's run is only repeated."""
    d = docs[f"latest/{market}"]
    today = pd.Timestamp(now).tz_convert(TIMEZONES[market]).date().isoformat()
    if d.get("newSession", True) or d["asOf"] >= today:
        return None
    name = holidays(market).get(today)
    why = f"The market was closed ({name})" if name else "The market was closed, or the price source is late"
    return f"{MARKETS[market].name}: no new closing prices since {_day(d['asOf'])}. {why}. Next session: " \
           f"{_day(next_session(market, today))}."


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
    rows = sorted(d["proposals"], key=lambda p: (p["action"] != "BUY SETUP", not p.get("isNew")))
    new = sum(1 for p in rows if p.get("isNew"))
    count = f"{d['found']} stocks pass the screen, {new} new in the top {len(rows)}." if rows else "No stock passes the screen."
    parts.append("\n".join([f"STOCKS\n{count}", *[_stock_line(p) for p in rows[:MAX_STOCKS]]]))

    ahead = _ahead(market, as_of, now)
    level = _average_line(NAMES[market], charts.get(market), markets.get(market, {}))
    parts.append("\n".join(["COMING UP", *ahead, *([f"• {level}"] if level else [])]))
    if calls:
        parts.append("\n".join(["OUTLOOK (saved, and checked later)", *[_odds_line(c) for c in calls],
                                "Odds near 50% mean nobody can tell. They are not a reason to trade."]))
    parts.append(f"Real but delayed prices. {TESTED[market]} No order was placed; you decide.")
    return {"title": f"{MARKETS[market].name} close, {_day(as_of)}", "message": "\n\n".join(parts)}
