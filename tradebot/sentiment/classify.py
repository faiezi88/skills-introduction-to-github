"""Judge one stock's move: LASTING, TEMPORARY, HYPE RISK, FALLING or UNCLEAR, with reasons and risks.

The limits below are judgement calls, not fitted to past data. HYPE RISK means the pattern looks like
moves that often collapse; it is never proof that somebody is manipulating the stock.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from ..analysis.canslim import _yoy
from ..analysis.indicators import avg_daily_value, sma

LASTING, TEMPORARY, HYPE, FALLING, UNCLEAR = "LASTING", "TEMPORARY", "HYPE RISK", "FALLING", "UNCLEAR"

DEAL = re.compile(r"takeover|buyout|privati[sz]ation|general offer", re.I)
GOOD_NEWS = re.compile(
    r"record (profit|revenue|earnings|quarter)|(profit|earnings|revenue|sales|income)\b.{0,30}\b(rise|rose|jump|surge|soar|grow|grew|climb|double|beat|higher|up)"
    r"|beats?\b.{0,20}(estimate|expectation)|(raise|lift|boost)s?\b.{0,25}(guidance|outlook|forecast)"
    r"|(win|won|secure|bag|land|award)(s|ed)?\b.{0,40}(contract|order|job|project|deal|tender)"
    r"|long-term .{0,20}agreement|(fda|regulatory) approv", re.I)
SHORT_LIVED = re.compile(
    r"upgrade(?! \w+ (system|plant|network))|price target|target price|top pick|rumou?r|speculat|takeover|buyout|privati[sz]ation|general offer|short squeeze|meme|most active"
    r"|(join|added to|inclusion in)\b.{0,25}(index|s&p|nasdaq|klci)|stock split|bonus issue", re.I)
# Guesses about future results, and one-off gains, say nothing about how the business is doing.
NOT_GOOD = re.compile(
    r"\b(could|might|will|targets|expected|likely|preview)\b|(?<!in )(?<!after )(?<!since )(?<!from )(?<!by )\bmay\b(?! \d)"
    r"|up next|\?|(?<!waste )disposal (gain|of)|gain (on|from) (the )?(disposal|sale)|divest|one-off|asset sale", re.I)
# Checked against made-up and real headlines in tests/test_sentiment.py; add a headline there before changing it.
RED_FLAG = re.compile(
    r"\bUMA\b|unusual market activity|limit[- ]down|probe|investigat(?!ional)|(?<!dismisses )lawsuit|sued|fraud|delist|going concern|PN17"
    r"|reverse (stock )?split|private placement|(share|stock|public|direct) offering|trading halt|suspen(d|sion)|downgrade|short seller"
    r"|bankrupt|chapter 11|legal action|summons|unpaid|\bdefault(s|ed)?\b|reprimand|restate"
    # trouble with the law, the auditor or lenders
    r"|(?<!pledge with )\bMACC\b(?! (clears?|cleared|chief)\b)|(?<!cardiac )(?<!heart )\barrest(s|ed)?\b(?! (tumou?r|cancer|decline|slide))"
    r"|(?<!fully )\bcharged (with (?!(leading|driving|overseeing|building|developing)\b)|in (court|us|cbt)\b|under\b.{0,30}\bact\b"
    r"|(for|over)\b.{0,40}(brib|graft|corrupt|false|cheat|launder|insider|breach|misappropriat|cbt))|\b(remanded|detained|statutory demand)\b"
    r"|(?<!dismisses )(?<!settles )(?<!withdraws )(?<!members' voluntary )(?<!members’ voluntary )winding[- ]up"
    r"(?!.{0,40}\b(withdrawn|dismissed|settled|struck out|set aside|dormant))|\b(material uncertainty|qualified opinion|disclaimer of opinion)"
    # raising money by selling new shares
    r"|(?<!human )rights issue"
    # falling profits
    r"|\bwarn(s|ed)?\b.{0,25}\b(lower|weaker|loss|slow|(profit|earnings|sales)\b(?! (soar|jump|surge|rise|beat)))"
    r"|\b(weaker|softer|poorer)\b((?!\b(lift|boost|help)).){0,15}\b(profit|earnings|results|quarter)"
    # Every repeated word must end in a space, or a title with a long number would take minutes to check.
    r"|\b(post|report|suffer|incur|record|register)(s|ed)? ((a|an|its|another|first|second|third|fourth|straight|consecutive|net|pre-?tax"
    r"|operating|annual|quarterly|half-year|full-year|(first|second|third|fourth)-quarter|surprise|huge|deeper-than-expected|rm|mil|million"
    r"|bil|billion|q[1-4]|[1-4]q\w{0,4}|(rm|us\$|s\$|\$)?\d[\d.,]*(mil|mln|bil|bln|bn|m|b)?) ){0,8}loss(es)?\b(?! (narrow|smaller|lower than))"
    r"|(profit|earnings|revenue)\b.{0,25}\b(fall|fell|drop|plunge|slump|decline|miss|tumble|slide|sink|halve)|(profit|earnings|revenue) (down|lower)\b"
    r"|profit warning|(?<!narrower )(?<!smaller )(?<!lower )net loss(?!(es)? (narrow|halve|shrink))|\b(wider|bigger|larger|deeper|surprise|unexpected) (net |quarterly )?loss"
    r"|(?<!weight )(?<!weight-)\bloss(es)?\b((?!\b(narrow|as|while|sales|revenue|profit))[^,;]){0,25}\b(rise|rose|widen|grow|grew|deepen|jump|surge)"
    r"|\b(swing|slip|fall|sink)s?\b[^,;]{0,15}\b(loss|the red)\b"
    # cut guidance
    r"|\b(cut|lower|slash|withdraw)(s|es|ed)?\b(?!.{0,12}\b(loss|capex|rates?|lift|boost|rais))[^,;]{0,25}(guidance|outlook|forecast)"
    r"|(guidance|outlook|forecast) (is )?(cut|lowered|slashed)"
    # lost business
    r"|\b(lose|loses|lost|terminate[sd]?|cancel(s|led)?)\b.{0,40}\b(contract|(?<!in )order|deal|tender|licen[cs]e|customer)"
    r"|\b(contract|order|deal|tender)\b.{0,15}\b(terminated|cancelled|canceled)", re.I)


def headline_counts(news: list[dict] | None, now: datetime | None = None) -> dict | None:
    """How busy the news is this week against the three weeks before, and what kind of news it is."""
    if news is None:
        return None
    week = ((now or datetime.now(timezone.utc)) - timedelta(days=7)).isoformat()
    recent = [n for n in news if n["at"] >= week]
    usual = (len(news) - len(recent)) / 3

    def pick(rx):
        return [n for n in news if rx.search(n["title"])]

    red = pick(RED_FLAG)
    return {"week": len(recent), "usual": round(usual, 1), "heat": round(len(recent) / max(usual, 1), 1),
            "good": [n for n in pick(GOOD_NEWS) if n not in red and not NOT_GOOD.search(n["title"])], "short": pick(SHORT_LIVED), "red": red}


def is_pinned(turnover: float | None, daily_vol: float, value: float) -> bool:
    """A Bursa price held unusually steady while 1% or more of the company changes hands every day.
    Several stocks looked like this just before losing half their value in days (see report.pinned_study)."""
    return turnover is not None and turnover >= 0.01 and daily_vol <= 0.02 and value >= 1_000_000


def price_facts(df: pd.DataFrame, shares: float | None = None) -> dict:
    c, v = df["Close"], df["Volume"]
    base = float(v.iloc[-55:-5].mean())
    ma50 = float(sma(c, 50).iloc[-1])
    turnover = float(v.iloc[-50:].mean()) / shares if shares else None
    daily_vol = float(c.pct_change().iloc[-50:].std())
    recent = c.iloc[-60:]
    return {"turnover": turnover, "daily_vol": daily_vol,
            "pinned": is_pinned(turnover, daily_vol, avg_daily_value(df, 50)),
            "worst_fall": float((recent / recent.cummax() - 1).min()),
            "close": float(c.iloc[-1]), "r5": float(c.iloc[-1] / c.iloc[-6] - 1),
            "r20": float(c.iloc[-1] / c.iloc[-21] - 1), "vol": float(v.iloc[-5:].mean()) / base if base else None,
            "above50": float(c.iloc[-1] / ma50 - 1),
            "off_high": float(c.iloc[-1] / df["High"].tail(252).max() - 1), "value": avg_daily_value(df, 20)}


def earnings(fund: dict | None) -> dict:
    """Latest quarter against a year earlier, and whether that quarter made a loss. None = no data."""
    f = fund or {}
    q = f.get("q_eps") if f.get("q_eps") is not None else f.get("q_net")
    g = _yoy(f.get("q_eps"))
    if g is None:
        g = _yoy(f.get("q_net"))
    a = f.get("a_eps")
    return {"growth": g, "loss": None if q is None or not len(q) else bool(q.iloc[-1] <= 0),
            "year_fell": None if a is None or len(a) < 2 else bool(a.iloc[-1] < a.iloc[-2])}


def classify(market: str, p: dict, rs: float | None, tt: int, earn: dict, news: dict | None,
             reddit: dict | None = None, uma: bool = False, suspended: bool = False, correction: bool = False) -> dict:
    """{"label", "why", "risks", "risk"}: reasons and risks are plain sentences."""
    cheap = 0.50 if market == "bursa" else 5.0
    thin = 500_000 if market == "bursa" else 10_000_000
    cur = "RM" if market == "bursa" else "$"
    g, loss = earn["growth"], earn["loss"]
    grew = g is not None and g >= 0.25 and not loss
    jumped = p["r5"] >= 0.15 or p["r20"] >= 0.30
    hype: list[str] = []
    risks: list[str] = []

    if p["r5"] >= 0.25:
        hype.append(f"up {p['r5']:.0%} in 5 days")
    elif p["r20"] >= 0.50:
        hype.append(f"up {p['r20']:.0%} in a month")
    if jumped and p["vol"] and p["vol"] >= 3:
        hype.append(f"volume {p['vol']:.0f} times normal")
    if jumped and p["close"] < cheap:
        hype.append(f"low price, under {cur}{cheap:g}")
    if jumped and loss:
        hype.append("the company made a loss last quarter")
    if jumped and news is not None and not news["good"] and not any(DEAL.search(n["title"]) for n in news["short"]):
        hype.append("no results, contract or guidance headline found to explain the rise")
    if reddit and reddit["mentions"] >= 50 and reddit["mentions"] >= 2 * max(reddit["before"], 1):
        hype.append(f"Reddit mentions jumped from {reddit['before']} to {reddit['mentions']} in a day")
    if p["worst_fall"] <= -0.40:
        risks.append(f"fell {-p['worst_fall']:.0%} from a peak within the last three months")
    if uma:
        risks.append("Bursa queried the company about unusual trading in the last two weeks")
    if suspended:
        risks.append("the US regulator recently suspended trading in this stock")

    if p["above50"] >= 0.25:
        risks.append(f"{p['above50']:.0%} above its 50-day average, so a pullback could be sharp")
    if p["above50"] < 0:
        risks.append(f"{-p['above50']:.1%} below its 50-day average, a sign of weakness")
    if correction:
        risks.append("the whole market is in a correction, when most stocks fall")
    if p["value"] < thin:
        risks.append(f"thin trading, about {cur}{p['value'] / 1e6:.1f}m a day, so it can be hard to sell")
    if loss:
        risks.append("made a loss in the latest quarter")
    elif g is not None and g < 0:
        risks.append(f"latest quarterly earnings fell {-g:.0%} from a year ago")
    elif g is None:
        risks.append("no comparable earnings data, so check the latest results yourself")
    if earn["year_fell"] and g is not None and g > 0:
        risks.append("the last full year's earnings fell, so one good quarter still has to be repeated")
    if news is None:
        risks.append("news was not checked")
    elif news["red"]:
        risks.append(f"warning in the news: \"{news['red'][0]['title']}\"")

    deal = [n for n in news["short"] if DEAL.search(n["title"])] if news else []
    why: list[str] = []
    if p["r20"] <= -0.20 or p["r5"] <= -0.15:
        label = FALLING
        why.append(f"{p['r5']:+.0%} in 5 days and {p['r20']:+.0%} in a month")
    elif p["pinned"]:
        label = HYPE
        why.append(f"price held unusually steady while about {p['turnover']:.1%} of the company changes hands each day, "
                   "a pattern seen before several sudden Bursa collapses")
    elif uma or suspended or (len(hype) >= 3 and not deal):
        label = HYPE
        why += hype or ["regulator or exchange action, see the risks"]
    elif grew and tt >= 7 and (rs or 0) >= 80 and p["r5"] < 0.25 and p["r20"] < 0.30 \
            and p["above50"] >= 0 and p["worst_fall"] > -0.40:
        label = LASTING
        why += [f"earnings up {g:.0%} on a year ago" if g < 5 else "earnings up more than 5 times on a year ago, from a low base",
                f"stronger than {rs:.0f}% of the market over 12 months", f"passes {tt} of 8 uptrend checks"]
        if news and news["good"]:
            why.append(f"news: \"{news['good'][0]['title']}\"")
    elif jumped or (news and news["heat"] >= 2.5 and news["week"] >= 5):
        label = TEMPORARY
        why += hype or ([f"{p['r5']:+.0%} in 5 days and {p['r20']:+.0%} in a month"] if jumped else [])
        if news and news["heat"] >= 2.5 and news["week"] >= 5:
            why.append(f"{news['week']} headlines this week against about {news['usual']:g} normally")
        if news and news["short"]:
            why.append(f"news: \"{(deal or news['short'])[0]['title']}\"")
        if deal:
            risks.append("the price depends on a deal that may not happen")
        if grew:
            why.append("earnings are growing, but the price or trend does not meet the LASTING rules")
        else:
            why.append("no earnings growth of 25% or more to support it")
    else:
        label = UNCLEAR
        why.append("strong price, but the earnings or trend evidence is incomplete" if (rs or 0) >= 80 else "nothing stands out")
    points = len(risks) + (4 if label in (HYPE, FALLING) else 1 if label == TEMPORARY else 0)
    # Unknown or bad news, a weak price, a short-lived move or a falling market is never "lower" risk.
    if news is None or news["red"] or correction or p["above50"] < 0 or label == TEMPORARY:
        points = max(points, 2)
    return {"label": label, "why": why, "risks": risks, "risk": "high" if points >= 4 else "medium" if points >= 2 else "lower"}
