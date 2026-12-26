"""Outside forces: commodities, geopolitics, and how the US market carries over to Bursa.

These links are measured (`links_study`, `python -m tradebot sentiment bursa --study`). They explain why a sector
moves at the same time as its driver. They have almost no power to predict the next month, so they are shown as a
tailwind or headwind next to a stock and never change its label.
"""

from __future__ import annotations

import csv
import io
import logging
import math
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from ..config import SETTINGS
from ..data.providers import get_provider
from . import sources

log = logging.getLogger(__name__)
YIELD = "US 10-year yield"   # a rate: shown as a level, never as a percentage change

DRIVERS = {   # name: free Yahoo symbol
    "Brent oil": "BZ=F", "Palm oil": "CPO=F", "Gold": "GC=F", "Copper": "HG=F", "Aluminium": "ALI=F",
    "Silver": "SI=F", "Platinum": "PL=F", "Iron ore": "TIO=F", "US steel": "HRC=F", "Cybersecurity stocks": "CIBR",
    "US chip stocks": "^SOX", "S&P 500": "^GSPC", "US 10-year yield": "^TNX", "US dollar index": "DX-Y.NYB",
    "USD/MYR": "MYR=X", "VIX fear index": "^VIX",
}

# Always shown, moving or not. Tin has no free Yahoo price, so it is only followed through the news.
METALS = ("Gold", "Silver", "Platinum", "Copper", "Aluminium", "Iron ore", "US steel")
EVENTS = Path(__file__).resolve().parents[2] / "data" / "events.csv"   # filled in by hand; see docs/sentiment.md
MYT = timezone(timedelta(hours=8))

# (market, driver, sign, words in Yahoo's industry name). Only links whose weekly correlation, after taking out the
# market's own move, was at least 0.12 with the same sign in both 2017-2021 and 2022-2026.
LINKS = [
    ("bursa", "Brent oil", 1, ("Oil & Gas",)),
    ("bursa", "US chip stocks", 1, ("Semiconductor",)),
    ("bursa", "Aluminium", 1, ("Aluminum",)),
    ("us", "Brent oil", 1, ("Oil & Gas",)),
    ("us", "Gold", 1, ("Gold",)),
    ("us", "Silver", 1, ("Silver",)),
    ("us", "Aluminium", 1, ("Aluminum",)),
    ("us", "Copper", 1, ("Copper", "Other Industrial Metals")),
    ("us", "US chip stocks", 1, ("Semiconductor",)),
    ("us", "US 10-year yield", -1, ("Utilities - Regulated",)),   # not independent power producers
]
# Named one by one, because Yahoo's industry is missing or too wide: "Farm Products" also holds poultry and egg
# companies, which do not follow palm oil. These are the companies the links were tested on.
EXTRA = {"Palm oil": {"1961.KL", "2445.KL", "5285.KL", "5027.KL", "1899.KL", "2291.KL", "5126.KL"}, "Gold": {"5080.KL", "0098.KL"},
         "Copper": {"5916.KL"},   # Malaysia Smelting makes tin; copper stands in for it
         # The fund holds the US stocks, so part of this link is the stocks moving with themselves. LGMS data starts in 2022.
         "Cybersecurity stocks": {"CRWD", "PANW", "FTNT", "ZS", "OKTA", "0249.KL"},
         "US chip stocks": {"7160.KL", "0128.KL", "7204.KL", "5398.KL", "5263.KL", "3336.KL", "8583.KL"}}

CIBR_HELD = {"CRWD", "PANW", "FTNT", "ZS", "OKTA"}

# Google News is searched only on these sites, because an open search returns mostly local stories from elsewhere.
_LOCAL = "site:theedgemalaysia.com OR site:thestar.com.my OR site:businesstoday.com.my OR site:nst.com.my"
_WORLD = f"site:reuters.com OR site:cnbc.com OR site:bloomberg.com OR site:finance.yahoo.com OR site:mining.com OR {_LOCAL}"
# (theme, news search, sites, words the headline must have, who it usually touches). The last part is a reading of
# the news, not a measured link.
THEMES = [
    ("Middle East and oil supply", 'Hormuz OR "oil prices" OR Iran', _WORLD, r"hormuz|\boil\b|iran|opec",
     "oil and gas, airlines, inflation and interest rates"),
    ("Metals", "(gold OR silver OR copper OR aluminium OR tin OR steel) price", _WORLD,
     r"\b(gold(?! medal)|silver(?! medal)|copper|alumin(i)?um|tin|steel|iron ore|metals?)\b", "gold and copper miners, Press Metal, Malaysia Smelting"),
    ("Cybersecurity", "cyberattack OR cybersecurity OR hackers", _WORLD, r"cyber|hack|data breach|ransomware",
     "CrowdStrike, Palo Alto, Fortinet, Okta, LGMS"),
    ("AI spending and data centres", '"data centre" OR "data center" OR "AI spending"', _WORLD, r"data cent(re|er)|\bAI\b.*(spend|capex|invest|chip|stock)|nvidia",
     "chip makers, Gamuda, Sunway Construction, YTL Power, Tenaga"),
    ("US-China trade and chips", '"export controls" OR "chip curbs" OR "trade truce" OR tariffs', _WORLD, r"chip|truce|tariff|export control",
     "chip makers in both markets, and Malaysian exporters"),
    ("US interest rates", '"Federal Reserve" OR "US inflation" OR "Treasury yields"', _WORLD, r"(?<!shoppers )\bfed\b(?! up)|federal reserve|treasury|yields|\bUS\b.*inflation",
     "growth stocks, gold, Bitcoin, the ringgit"),
    ("Malaysian contracts", "(bags OR secures OR wins OR awarded) contract", _LOCAL, r"\b(bags?|secures?|wins?|awarded|lands)\b.*\b(contract|job|order|deal|project|subcontract|works|RM ?\d)",
     "the company named; check that its sales and earnings are growing too"),
    ("Malaysian results", '"net profit" OR "quarterly profit"', _LOCAL, r"^(?!.*\b(fall|fell|drop|plunge|slump|lower|loss|decline|down)).*((profit|earnings).*\b(up|jump|rise|rose|surge|double|triple|soar|record)|\b(record|doubles?|triples?)\b.*(profit|earnings))",
     "the company named; look for growth of 25% or more"),
    ("Malaysian politics", "Anwar OR election OR ringgit", _LOCAL, r"\bGE16\b|election|ringgit|parliament|barisan|coalition|dissol",
     "the ringgit, banks and government-linked projects"),
]


def _old(last: pd.Timestamp, days: int, today: pd.Timestamp | None) -> bool:
    return ((today or pd.Timestamp.now()) - last).days > days


def state(close: pd.Series, today: pd.Timestamp | None = None) -> dict | None:
    """Direction over 20 sessions, judged against how much this driver normally moves. None if out of date."""
    c = close.dropna()
    if len(c) < 130 or _old(c.index[-1], 7, today):
        return None
    move = float(c.iloc[-1] / c.iloc[-21] - 1)
    normal = float(c.pct_change().iloc[-126:].std()) * math.sqrt(20)
    size = move / normal if normal else 0.0
    return {"last": float(c.iloc[-1]), "asOf": c.index[-1].date().isoformat(), "before": float(c.iloc[-21]), "day": float(c.iloc[-1] / c.iloc[-2] - 1),
            "r20": move, "r60": float(c.iloc[-1] / c.iloc[-61] - 1), "off_high": float(c.iloc[-1] / c.iloc[-252:].max() - 1), "size": round(size, 2), "trend": "rising" if size >= 0.75 else "falling" if size <= -0.75 else "flat"}


def drivers() -> dict[str, dict]:
    p = get_provider("stock")
    out = {}
    for n, s in DRIVERS.items():
        try:
            out[n] = state(p.history(s)["Close"])
        except Exception as e:   # one missing price must not stop the report
            log.warning("%s not available: %s", n, e)
            out[n] = None
    return {n: s for n, s in out.items() if s}


def linked(market: str, symbol: str, industry: str | None) -> list[tuple[str, int]]:
    """Drivers that this stock's sector has moved with: [(driver, sign)]."""
    hit = [(d, sign) for m, d, sign, words in LINKS if m == market and any(w in (industry or "") for w in words)]
    return hit + [(d, 1) for d, members in EXTRA.items() if symbol in members and d not in [h[0] for h in hit]]


def _move(name: str, s: dict) -> str:
    return f"{s['before']:.2f}% to {s['last']:.2f}%" if name == YIELD else f"{s['r20']:+.0%}"


def effect(links: list[tuple[str, int]], now: dict[str, dict], symbol: str = "") -> dict:
    """{"tailwinds", "headwinds"}: plain sentences. A flat driver says nothing."""
    out = {"tailwinds": [], "headwinds": []}
    for d, sign in links:
        s = now.get(d)
        if s and s["trend"] != "flat":
            side = "tailwinds" if (s["trend"] == "rising") == (sign > 0) else "headwinds"
            out[side].append(f"{d} {s['trend']}, {_move(d, s)} in 20 trading days"
                             + (" (the fund measured holds this stock)" if symbol in CIBR_HELD and d == "Cybersecurity stocks" else ""))
    return out


def overnight(now: dict[str, dict], session: str) -> str | None:
    """What a big US chip session usually means for Bursa technology stocks the next morning. `session` is the
    report's own closing date: an earlier US session has already been traded on Bursa, so nothing is said."""
    s = now.get("US chip stocks")
    if not s or abs(s["day"]) < 0.04 or s["asOf"] < session:
        return None
    way = "fell" if s["day"] < 0 else "rose"
    return (f"US chip stocks {way} {abs(s['day']):.1%} on {s['asOf']}. After moves this big, Bursa technology stocks usually "
            f"{'open lower' if s['day'] < 0 else 'open higher'} the next session. Most of the move is in the opening price, so it is hard to trade.")


# ---------------------------------------------------------------- geopolitics
def gpr() -> pd.Series | None:
    """Daily Geopolitical Risk index (Caldara and Iacoviello, CC BY): share of newspaper articles on wars, threats
    and terrorism. 100 is the 1985-2019 average. Refreshed on Mondays."""
    def fetch():
        raw = sources._get("https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta").content
        d = pd.read_stata(io.BytesIO(raw), columns=["date", "GPRD"])
        return d.set_index(pd.to_datetime(d["date"]))["GPRD"].dropna()

    return None if SETTINGS.demo else sources._safe("Geopolitical risk index", "gpr", 24 * sources.HOUR, fetch)


def gpr_state(s: pd.Series | None, today: pd.Timestamp | None = None) -> dict | None:
    if s is None or len(s) < 400 or _old(s.index[-1], 14, today):
        return None
    week = s.rolling(7).mean().dropna()
    now = float(week.iloc[-1])
    pct = float((week.loc["2017":] < now).mean())
    return {"value": round(now), "percentile": round(pct, 2), "asOf": s.index[-1].date().isoformat(),
            "level": "very high" if pct >= 0.95 else "high" if pct >= 0.80 else "normal" if pct >= 0.30 else "low"}


def themes(top: int = 3, days: int = 3) -> list[dict]:
    """The most relevant recent headlines per theme. "headlines" is None when the news could not be read."""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    out = []
    for name, query, sites, words, touches in THEMES:
        items = None if SETTINGS.demo else sources.search_news(f"({query}) ({sites})", days)
        keep = [i for i in items or [] if i["at"] >= since and re.search(words, i["title"], re.I)]
        out.append({"theme": name, "touches": touches, "headlines": None if items is None else keep[:top]})
    return out


def upcoming(session: str, market: str, days: int = 10, now: datetime | None = None) -> list[dict] | None:
    """Known dates from data/events.csv in the `days` after a session, in Malaysia time. Anything already past is left
    out; US data due on the evening after a Bursa close is kept. None when the calendar is missing or has run out."""
    now = (now or datetime.now(MYT)).astimezone(MYT)
    try:
        with open(EVENTS, newline="") as f:
            rows = list(csv.DictReader(f))
    except OSError as e:
        log.warning("event calendar not available: %s", e)
        return None
    first, today = date.fromisoformat(session), now.date().isoformat()
    if not rows or max(r["date"] for r in rows) < today:
        return None
    last = (first + timedelta(days=days)).isoformat()

    def ahead(e):
        same_day = e["date"] == session and e["time_myt"] > "17:00"
        past = e["date"] < today or (e["date"] == today and e["time_myt"] and e["time_myt"] <= now.strftime("%H:%M"))
        return (session < e["date"] <= last or same_day) and not past

    return [e for e in rows if e["market"] in ("all", market) and ahead(e)]


def snapshot(session: str, market: str = "bursa") -> dict:
    now = drivers()
    return {"drivers": now, "gpr": gpr_state(gpr()), "themes": themes(), "overnight": overnight(now, session),
            "events": upcoming(session, market)}


def lines(m: dict) -> list[str]:
    moving = [f"{n} {_move(n, s)}" for n, s in m["drivers"].items() if s["trend"] != "flat" and n not in METALS]
    g = m["gpr"]
    out = ["Forces: " + (", ".join(moving) + " in 20 trading days" if moving else "no unusual oil, palm oil, currency, rate or sector moves")
           + (f"; geopolitical risk {g['level']} ({g['value']} in the week to {g['asOf']}, higher than {g['percentile']:.0%} of weeks since 2017)" if g else "; geopolitical risk NOT CHECKED")]
    if missing := [n for n in DRIVERS if n not in m["drivers"]]:
        out[0] += "; NOT CHECKED: " + ", ".join(missing)
    metals = [f"{n} {s['r20']:+.0%} / {s['r60']:+.0%} ({s['off_high']:.0%})" for n in METALS if (s := m["drivers"].get(n))]
    if metals:
        out.append("Metals, 20 / 60 trading days (against the 1-year high): " + ", ".join(metals))
    if m["overnight"]:
        out.append(m["overnight"])
    if m["events"] is None:
        out.append("Coming up: event calendar NOT CHECKED")
    elif m["events"]:
        out.append("Coming up: " + "; ".join(f"{e['date']} {e['time_myt']}".strip() + f" {e['event']}" for e in m["events"]))
    return out


def theme_lines(m: dict) -> list[str]:
    out = ["\n== DAILY SCAN (recent headlines and who they touch; not measured) =="]
    for t in m["themes"]:
        out.append(f"{t['theme']} -> {t['touches']}")
        out += ["   NOT CHECKED"] if t["headlines"] is None else [f"   {h['title']}" for h in t["headlines"]] or ["   no headlines in 3 days"]
    return out


# ---------------------------------------------------------------- are the links real?
STUDY = {   # sector: (benchmark, driver, stocks or fund)
    "Bursa plantations": ("^KLSE", "Palm oil", "1961.KL 2445.KL 5285.KL 2291.KL 5027.KL 5126.KL 1899.KL"),
    "Bursa oil and gas": ("^KLSE", "Brent oil", "5210.KL 5199.KL 7293.KL 7277.KL 5141.KL 5243.KL 5133.KL"),
    "Bursa technology": ("^KLSE", "US chip stocks", "0166.KL 3867.KL 7160.KL 0097.KL 0128.KL 5005.KL 7204.KL"),
    "Bursa construction": ("^KLSE", "US chip stocks", "5398.KL 5263.KL 3336.KL 8583.KL"),
    "Press Metal": ("^KLSE", "Aluminium", "8869.KL"),
    "Poh Kong": ("^KLSE", "Gold", "5080.KL"),
    "Bursa airlines": ("^KLSE", "Brent oil", "5099.KL 5238.KL"),
    "Bursa gloves": ("^KLSE", "VIX fear index", "7113.KL 5168.KL 7153.KL 7106.KL"),
    "Bursa banks": ("^KLSE", "US 10-year yield", "1155.KL 1295.KL 1023.KL 5819.KL 1066.KL 1015.KL"),
    "US energy": ("^GSPC", "Brent oil", "XLE"), "US gold miners": ("^GSPC", "Gold", "GDX"),
    "US silver miners": ("^GSPC", "Silver", "SIL"), "US aluminium makers": ("^GSPC", "Aluminium", "AA CENX"),
    "US cybersecurity": ("^GSPC", "Cybersecurity stocks", "CRWD PANW FTNT ZS OKTA"),
    "LGMS": ("^KLSE", "Cybersecurity stocks", "0249.KL"), "Malaysia Smelting": ("^KLSE", "Copper", "5916.KL"),
    "Bursa gold": ("^KLSE", "Gold", "5080.KL 0098.KL"), "Bursa steel": ("^KLSE", "Iron ore", "6556.KL 5010.KL 5098.KL 3778.KL"),
    "US steel makers": ("^GSPC", "Iron ore", "SLX"),
    "US copper miners": ("^GSPC", "Copper", "COPX"), "US chips": ("^GSPC", "US chip stocks", "SMH"),
    "US utilities": ("^GSPC", "US 10-year yield", "XLU"), "US airlines": ("^GSPC", "Brent oil", "JETS"),
}


def links_study() -> pd.DataFrame:
    """Per sector: weekly correlation with its driver (market move taken out) in two halves, then whether the driver's
    last 20 sessions say anything about the sector's next 20. Stocks were picked knowing which ones survive."""
    p = get_provider("stock")
    names = {s for _, _, x in STUDY.values() for s in x.split()} | {b for b, _, _ in STUDY.values()} | set(DRIVERS.values())
    frames = p.bulk_history(sorted(names), period="10y")
    c = pd.DataFrame({s: d["Close"] for s, d in frames.items()}).ffill(limit=5)
    week, month = c.resample("W-FRI").last().pct_change(fill_method=None), c.iloc[::20].pct_change(fill_method=None)
    rows = []
    for sector, (bench, driver, members) in STUDY.items():
        cols = [s for s in members.split() if s in c]
        if not cols or bench not in c or DRIVERS[driver] not in c:
            continue
        w = pd.DataFrame({"y": week[cols].clip(-0.3, 0.3).mean(axis=1), "b": week[bench], "d": week[DRIVERS[driver]]}).dropna()
        w["y"] -= w["b"] * w["y"].cov(w["b"]) / w["b"].var()
        m = pd.DataFrame({"y": month[cols].clip(-0.5, 0.5).mean(axis=1) - month[bench], "d": month[DRIVERS[driver]]})
        m["next"] = m["y"].shift(-1)
        m, half = m.dropna(), len(w) // 2
        rows.append({"sector": sector, "driver": driver, "first_half": w["y"][:half].corr(w["d"][:half]),
                     "second_half": w["y"][half:].corr(w["d"][half:]), "next_month": m["next"].corr(m["d"]), "months": len(m)})
    return pd.DataFrame(rows).round(2)
