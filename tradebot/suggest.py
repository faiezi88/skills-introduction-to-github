"""One plain suggestion for each analysed stock: Buy, Watch or Skip, with the reasons. The owner decides.

The checks are O'Neil's and Minervini's: a market in an uptrend, growing profit or sales, and no warning signs. They only
read what the analysis already found and change no score, buy point, stop or size. They are NOT backtested, and on past
prices the same kind of signs did not show which stocks would rise. So each suggestion is saved with the predictions,
and the weekly review compares the stocks we said to watch with the ones we said to skip."""
from __future__ import annotations

import pandas as pd

from .config import MARKETS, SETTINGS
from .strategy.proposals import size_position

FIRST = 3                  # how many stocks per market are named as the ones to look at first
CHASE = 0.05               # O'Neil: don't buy more than 5% above the buy point
RESULTS_DAYS = 7           # no new buy this close to company results
GROWTH = {"Quarterly profit up 25% or more": "profit", "Quarterly sales up 20% or more": "sales"}
ONE_OFF = "operating profit fell, so the rise in profit may be a one-off"
LOW_BASE = "profit grew from a low base a year earlier"
STRENGTH = {"Relative strength of 90 or more": "stronger than 90% of the market", "More volume on rising days": "more buying than selling volume",
            "Price and volume have gone quiet": "price and volume have gone quiet", "Close to a chart pattern's buy point": "close to a pattern's buy point",
            "Broke out of a chart pattern's buy point": "broke out of a pattern"}
STOPPERS = {"Loss-making quarter": "it lost money in its latest quarter", "Quarterly profit fell": "its quarterly profit fell",
            "Far above its 50-day average": "it has run far above its 50-day average, so buying now would be chasing",
            "More volume on falling days": "more volume trades on falling days, a sign of selling",
            "A chart pattern failed or fell back": "its chart pattern failed or fell back"}
CAUTIONS = {"Quarterly sales fell": "quarterly sales fell", "Debt above 1.5 times equity": "high debt", "Negative equity": "debts are larger than its assets"}
TITLE = {"bursa": "Bursa", "us": "the US market", "crypto": "Bitcoin"}


def _money(x: float) -> str:
    return f"{x:,.3f}" if x < 1 else f"{x:,.2f}"


def _join(a: list[str]) -> str:
    return a[0] if len(a) == 1 else ", ".join(a[:-1]) + " and " + a[-1]


def suggest(market: str, p: dict, points: list, company: dict, status: str | None, as_of: str) -> dict:
    """{"call", "text", "why", "against", "plan", "code"} for one listed stock. `code` is the call, except for a skip that
    only comes from missing data or the account's size: that says nothing about the stock, so it is not scored."""
    names = [t for t, _ in points]
    growth, notes = company.get("growth") or {}, company.get("cautions") or []
    grows = [k for k in GROWTH if k in names and not (GROWTH[k] == "profit" and "one-off" in notes)]
    word = {"profit": "earnings per share" if growth.get("by_share") else "profit", "sales": "sales"}
    why = [f"quarterly {word[GROWTH[k]]} up {growth.get(GROWTH[k]) or 0:.0%}" if growth.get(GROWTH[k]) else k[0].lower() + k[1:] for k in grows]
    if why and growth.get("end"):
        end = pd.Timestamp(growth["end"])
        why[-1] += f" (quarter to {end.day} {end:%b %Y})"
    why += [v for k, v in STRENGTH.items() if k in names]
    stop = [v for k, v in STOPPERS.items() if k in names]
    against = stop + [v for k, v in CAUTIONS.items() if k in names]
    against += [ONE_OFF] if "one-off" in notes else [LOW_BASE] if "low base" in notes else []
    code = "skip"
    close, entry = p["close"], p["entry"]
    spec = MARKETS[market]
    full, _ = size_position(entry, p["stop"], SETTINGS.capital.get(spec.currency, 0), spec.lot_size, 1.0)
    if str(p.get("price_check") or "").startswith("differs"):
        stop.append("two price sources disagree, so the numbers can't be trusted")
        code = "no data"
    if not full:
        code = code if stop else "too expensive"
        stop.append("one lot is too much for your account size")
    against += [x for x in stop if x not in against]
    plan = (f"Buy only if it trades above {_money(entry)}, best with at least 1.4 times normal volume, and not above "
            f"{_money(entry * (1 + CHASE))}. Stop at {_money(p['stop'])}, {1 - p['stop'] / entry:.1%} lower.")
    due = company.get("results")
    if not due:
        against.append("the date of its next results is unknown, so check it")
    soon = due and 0 <= (pd.Timestamp(due) - pd.Timestamp(as_of)).days <= RESULTS_DAYS
    if stop:
        call, text = "skip", f"Skip for now: {_join(stop[:2])}."
    elif not grows:
        code = code if _known(company) else "no data"
        call, text = "skip", "Skip for now: " + ("its latest quarter shows no strong growth in profit or sales." if _known(company)
                                                 else "the company figures are too incomplete to show growth.")
    elif status == "Correction":
        call, text = "watch", f"Watch, don't buy yet: {TITLE[market]} is in a correction. Look again when the market is back in an uptrend."
    elif status not in ("Confirmed Uptrend", "Uptrend Under Pressure"):
        call, text = "watch", "Watch, don't buy yet: the market's direction is unknown."
    elif soon:
        call, text = "watch", "Watch, don't buy yet: company results are due within a week and can move the price a lot."
    elif close > entry * (1 + CHASE):
        call, text = "watch", "Watch, don't chase: it is already more than 5% above its buy point."
    elif p["action"] != "BUY SETUP":
        call, text = "watch", "Watch: it has no buy setup yet."
    elif not p.get("shares"):
        call, text = "watch", "Watch: at today's reduced size your account can't buy one lot."
    else:
        call = "buy"
        text = f"Possible buy above {_money(entry)}" + (", at reduced size because the uptrend is under pressure." if status != "Confirmed Uptrend" else ".")
    return {"call": call, "text": text, "why": why, "against": against, "plan": None if call == "skip" else plan,
            "code": code if call == "skip" else call}


def _known(company: dict) -> bool:
    g = company.get("growth") or {}
    return g.get("profit") is not None and g.get("sales") is not None


def bitcoin(signal: str) -> dict:
    """Follows the bot's own Bitcoin signal, which was backtested."""
    if signal.startswith("AVOID"):
        return {"call": "skip", "text": "Stay out for now: the bot's Bitcoin signal is to hold cash.", "why": [], "against": [], "plan": None, "code": "bitcoin"}
    if signal.startswith("BUY"):
        return {"call": "buy", "text": "Possible buy: the bot's Bitcoin signal is in its buy zone.", "why": [], "against": [], "plan": None, "code": "bitcoin"}
    return {"call": "watch", "text": "Watch: the bot's Bitcoin signal is not in its buy zone.", "why": [], "against": [], "plan": None, "code": "bitcoin"}


def rank(items: list[tuple[dict, dict]]) -> list[str]:
    """Number the best few as `first` and return their symbols. items = [(proposal row, suggestion)].

    Buys come before watches, then more good signs less the cautions, then the one closest to its buy point."""
    able = [(p, s) for p, s in items if s["call"] != "skip"]
    able.sort(key=lambda x: (x[1]["call"] != "buy", sum("unknown" not in t for t in x[1]["against"]) - len(x[1]["why"]), abs(x[0]["entry"] / x[0]["close"] - 1)))
    for i, (_, s) in enumerate(able[:FIRST], 1):
        s["first"] = i
    return [p["symbol"] for p, _ in able[:FIRST]]


def advice(market: str, items: list[tuple[dict, dict]], status: str | None) -> dict:
    """The short answer for the whole list."""
    first = rank(items)
    n = {k: sum(s["call"] == k for _, s in items) for k in ("buy", "watch", "skip")}
    if n["buy"]:
        text = f"{n['buy']} possible {'buy' if n['buy'] == 1 else 'buys'}. Try {'it' if n['buy'] == 1 else 'them'} on paper first: the rules behind a buy did not beat an index fund on past prices."
    elif status == "Correction":
        text = f"Buy nothing new now. {TITLE[market][0].upper() + TITLE[market][1:]} is in a correction, and the rules buy only in an uptrend."
    else:
        text = "Buy nothing new now. No stock on today's list passes every check."
    return {"text": text, "first": first, **n}
