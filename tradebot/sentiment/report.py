"""Pick the stocks worth a look, collect their signals and classify them. Never places an order."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..analysis.indicators import avg_daily_value
from ..analysis.market import assess_market
from ..analysis.rs import rs_ratings
from ..analysis.trend_template import trend_template
from ..config import MARKETS, SETTINGS
from ..data.providers import get_provider
from ..data.universe import load_universe
from . import macro, sources
from .classify import FALLING, HYPE, LASTING, TEMPORARY, UNCLEAR, classify, earnings, headline_counts, price_facts

ORDER = [LASTING, TEMPORARY, HYPE, FALLING, UNCLEAR]
UNTESTED = ("The labels are NOT backtested. LASTING means backed by earnings and an uptrend today, not a forecast; "
            "HYPE RISK is a pattern, not proof of manipulation.")
MIN_VALUE = {"bursa": 200_000, "us": 5_000_000}   # daily value traded; lower than the scan, to catch small-cap hype


def pick_candidates(market: str, frames: dict, rs: dict, tt: dict, talked: list[str] = (), shares: dict | None = None,
                    leaders: int = 25, movers: int = 20) -> list[str]:
    """Market leaders, unusual movers (up or down on heavy volume), and stocks people are talking about."""
    spec = MARKETS[market]
    live = {s: d for s, d in frames.items() if avg_daily_value(d, 20) >= MIN_VALUE[market]}
    lead = [s for s in live if tt[s] >= 7 and rs.get(s, 0) >= 80
            and frames[s]["Close"].iloc[-1] >= spec.min_price and avg_daily_value(frames[s]) >= spec.min_avg_value]
    lead.sort(key=lambda s: rs[s], reverse=True)
    facts = {s: price_facts(d, (shares or {}).get(s)) for s, d in live.items()}
    pinned = [s for s, p in facts.items() if p["pinned"]]
    odd = [s for s, p in facts.items() if p["r5"] <= -0.15 or ((p["vol"] or 0) >= 2 and (p["r5"] >= 0.15 or p["r20"] >= 0.30))]
    odd.sort(key=lambda s: abs(facts[s]["r5"]), reverse=True)
    return list(dict.fromkeys(lead[:leaders] + odd[:movers] + pinned + [s for s in talked if s in frames]))




def reddit_rising(reddit: dict | None, top: int = 8) -> list[dict]:
    """Tickers whose Reddit mentions at least doubled in a day, including ones outside the S&P 1500."""
    hot = [{"symbol": s, **m} for s, m in (reddit or {}).items() if m["mentions"] >= 20 and m["mentions"] >= 2 * max(m["before"], 1)]
    return sorted(hot, key=lambda m: -m["mentions"])[:top]


def analyse(market: str, progress=None) -> dict:
    say = progress or (lambda m: None)
    provider = get_provider("stock")
    uni = load_universe(market)
    names, shariah = (dict(zip(uni["symbol"], uni[c])) for c in ("name", "shariah"))
    say("prices")
    frames = {s: d for s, d in provider.bulk_history(list(uni["symbol"])).items() if len(d) >= 130}
    if not frames:
        raise RuntimeError(f"no {market} prices came back")
    newest = max(d.index[-1] for d in frames.values())
    frames = {s: d for s, d in frames.items() if (newest - d.index[-1]).days <= 7}
    rs = rs_ratings(frames)
    tt = {s: trend_template(d, rs.get(s))["passed"] for s, d in frames.items()}
    status = assess_market(provider.history(MARKETS[market].index_symbol), MARKETS[market].name)

    say("news and social media")
    demo = SETTINGS.demo
    reddit = sources.reddit_mentions() if market == "us" and not demo else None
    talked = sorted(reddit, key=lambda s: reddit[s]["rank"])[:15] if reddit else []
    uma = sources.uma_headlines() if market == "bursa" and not demo else None
    # 1818.KL is the exchange itself, named in every one of these stories.
    queried = [s for s in frames if s != "1818.KL" and any(sources.mentions(h["title"], names[s]) for h in uma or [])]
    shares = sources.bursa_shares() if market == "bursa" and not demo else None
    symbols = pick_candidates(market, frames, rs, tt, talked + queried, shares)
    if demo:
        news = {}
    elif market == "us":
        news = sources.alpaca_news(symbols) or {}
    else:
        news = {s: sources.google_news(names[s]) for s in symbols}
    halted = sources.sec_suspensions() if market == "us" and not demo else None
    say("earnings")
    with ThreadPoolExecutor(max_workers=4) as ex:
        funds = dict(zip(symbols, ex.map(provider.fundamentals, symbols)))

    say("commodities and world news")
    world = macro.snapshot(newest.date().isoformat(), market)
    rows = []
    for s in symbols:
        p, n = price_facts(frames[s], (shares or {}).get(s)), headline_counts(news.get(s))
        e = earnings(funds[s])
        r = classify(market, p, rs.get(s), tt[s], e, n, (reddit or {}).get(s), s in queried,
                     any(names[s].lower() in h["title"].lower() for h in halted or []),
                     correction=status.get("status") == "Correction")
        rows.append({"symbol": s, "name": names[s], "shariah": shariah[s], **r, **p,
                     "macro": macro.effect(macro.linked(market, s, funds[s].get("industry")), world["drivers"], s), "rs": rs.get(s), "tt": tt[s],
                     "eps_growth": e["growth"], "sector": funds[s].get("sector"),
                     "headlines_week": n and n["week"], "headlines_usual": n and n["usual"],
                     "reddit": (reddit or {}).get(s, {}).get("mentions"),
                     "top_news": [] if not n else (n["red"][:1] + n["good"][:2] + n["short"][:1])})
    rows.sort(key=lambda r: (ORDER.index(r["label"]), -(r["rs"] or 0)))

    checked = {"Yahoo prices": True, "Commodities and rates": len(world["drivers"]) == len(macro.DRIVERS),
               "Geopolitical risk index": world["gpr"] is not None,
               "World headlines": all(t["headlines"] is not None for t in world["themes"])}
    if market == "us":
        checked |= {"Alpaca news": bool(news), "Reddit mentions": reddit is not None, "SEC suspensions": halted is not None}
    else:
        checked |= {"Google News": bool(news) and all(v is not None for v in news.values()), "Bursa trading queries": uma is not None,
                    "Share counts": shares is not None}
    return {"market": market, "asOf": newest.date().isoformat(), "createdAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data": "demo data, not real" if demo else "real, delayed (Yahoo daily closes)",
            "note": UNTESTED, "status": status.get("status"), "advice": status.get("advice"), "sources": checked,
            "reddit_rising": reddit_rising(reddit), "world": world, "scanned": len(frames), "rows": rows}


def bitcoin() -> dict:
    fg = None if SETTINGS.demo else sources.fear_greed()
    df = get_provider("stock").history("BTC-USD")
    p = price_facts(df) if len(df) > 60 else None
    note = "Sentiment not available"
    if fg:
        note = ("Extreme fear: a poor time to panic sell, but not a buy signal until the trend turns up" if fg["value"] <= 25 else
                "Extreme greed: a poor time to chase" if fg["value"] >= 75 else "Sentiment is not at an extreme")
    return {"price": p, "fear_greed": fg, "note": note, "credit": "Fear & Greed index by alternative.me"}


def compare(new: dict, old: dict | None) -> list[str]:
    """What changed since the previous report, in plain sentences."""
    if not old:
        return []
    was = {r["symbol"]: r["label"] for r in old["rows"]}
    return [f"{r['name']} ({r['symbol']}): {was.get(r['symbol'], 'not listed')} -> {r['label']}"
            for r in new["rows"] if r["label"] != UNCLEAR and was.get(r["symbol"]) != r["label"]]


def save(rep: dict, folder: Path) -> tuple[Path, dict | None]:
    """Write one file per market and session. Returns it and the report before it, if any."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{rep['market']}-{rep['asOf']}.json"
    older = sorted(f for f in folder.glob(f"{rep['market']}-*.json") if f.name < path.name)
    old = json.loads(older[-1].read_text()) if older else None
    path.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=_plain))
    return path, old


def _plain(x):
    if hasattr(x, "item"):
        return x.item()
    raise TypeError(type(x))


def text(rep: dict, top: int = 12) -> str:
    cur = MARKETS[rep["market"]].currency
    out = [f"{MARKETS[rep['market']].name}: close of {rep['asOf']}, {rep['data']}",
           f"Market: {rep['status']}. {rep['advice'] or ''}",
           "Sources: " + ", ".join(f"{k} {'ok' if v else 'NOT CHECKED'}" for k, v in rep["sources"].items()),
           *macro.lines(rep["world"]),
           UNTESTED,
           f"{len(rep['rows'])} of {rep['scanned']} stocks looked at"]
    for label in ORDER[:-1]:
        rows = [r for r in rep["rows"] if r["label"] == label]
        out.append(f"\n== {label} ({len(rows)}) ==")
        for r in rows[:top]:
            tag = f" shariah={r['shariah']}" if rep["market"] == "bursa" else ""
            out.append(f"{r['symbol']} {r['name']} {cur} {r['close']:.3f} risk={r['risk']}{tag}")
            out.append("   why:  " + "; ".join(r["why"]))
            if r["risks"]:
                out.append("   risk: " + "; ".join(r["risks"]))
            for side in ("tailwinds", "headwinds"):
                if r["macro"][side]:
                    out.append(f"   {side[:-1]}: " + "; ".join(r["macro"][side]))
    out += macro.theme_lines(rep["world"])
    if rep["reddit_rising"]:
        out.append("\nSuddenly discussed on Reddit (a warning, not a tip): "
                   + ", ".join(f"{m['symbol']} {m['before']} -> {m['mentions']}" for m in rep["reddit_rising"]))
    return "\n".join(out)


# ---------------------------------------------------------------- what surges did in the past
def surge_study(market: str) -> pd.DataFrame:
    """After a stock jumps 15%+ or 25%+ in 5 days on 3x volume, what happened next, buying one day later?

    "vs_market" compares with the median liquid stock over the same days. Yahoo lists only stocks that
    still trade, so delisted failures are missing and real results were probably worse. No costs included."""
    frames = get_provider("stock").bulk_history(list(load_universe(market)["symbol"]))
    c = pd.DataFrame({s: d["Close"] for s, d in frames.items()}).ffill(limit=5)
    v = pd.DataFrame({s: d["Volume"] for s, d in frames.items()}).reindex(c.index)
    usual = v.rolling(50).mean().shift(5)
    liquid = ((c * v).rolling(50).mean().shift(5) >= MIN_VALUE[market]) & (c.shift(5) >= (0.20 if market == "bursa" else 5))
    r5, busy = c.pct_change(5, fill_method=None), v.rolling(5).mean() / usual >= 3
    rows = []
    for jump in (0.15, 0.25):
        hit = liquid & (r5 >= jump) & busy
        first = hit & ~(hit.astype(int).shift(1, fill_value=0).rolling(20, min_periods=1).max() > 0)
        for days in (20, 60):
            fwd = c.shift(-days - 1) / c.shift(-1) - 1
            gap = fwd.sub(fwd.where(liquid).median(axis=1), axis=0)
            a, b = fwd.where(first).stack().dropna(), gap.where(first).stack().dropna()
            rows.append({"jump": jump, "days_after": days, "cases": len(a), "median": a.median(), "mean": a.mean(),
                         "rose": (a > 0).mean(), "fell_20pct": (a <= -0.2).mean(), "gained_20pct": (a >= 0.2).mean(),
                         "vs_market": b.median()})
    return pd.DataFrame(rows)


def pinned_study(until: str | None = None) -> dict:
    """How often a "pinned" Bursa stock (see classify.is_pinned) lost 45%+ in 3 days within the next 60
    sessions, against other liquid stocks. Checked every 20 sessions. `until` leaves out later collapses.

    Weak evidence: few stocks, today's share counts used for the past, and the pattern was noticed after
    seeing the December 2026 collapses. Yahoo also lacks delisted stocks."""
    shares = pd.Series(sources.bursa_shares() or {}, dtype=float)
    frames = get_provider("stock").bulk_history(list(load_universe("bursa")["symbol"]))
    c = pd.DataFrame({s: d["Close"] for s, d in frames.items() if len(d) > 130 and s in shares}).ffill(limit=5)
    v = pd.DataFrame({s: frames[s]["Volume"] for s in c}).reindex(c.index)
    if until:
        c, v = c.loc[:until], v.loc[:until]
    turnover = v.rolling(50).mean() / shares.reindex(c.columns)
    vol = c.pct_change(fill_method=None).rolling(50).std()
    value = (c * v).rolling(50).mean()
    collapse = c.pct_change(3, fill_method=None) <= -0.45
    n = {"pinned": 0, "other": 0}
    hits = {"pinned": 0, "other": 0}
    seen, fell = set(), set()
    for i in range(60, len(c) - 60, 20):
        liquid = (value.iloc[i] >= 1e6) & (c.iloc[i] >= 0.20)
        flag = liquid & (turnover.iloc[i] >= 0.01) & (vol.iloc[i] <= 0.02)
        later = collapse.iloc[i + 1:i + 61].any()
        for k, m in (("pinned", flag), ("other", liquid & ~flag)):
            n[k] += int(m.sum())
            hits[k] += int((m & later).sum())
        seen |= set(c.columns[flag])
        fell |= set(c.columns[flag & later])
    return {"pinned_checks": n["pinned"], "pinned_stocks": len(seen), "pinned_stocks_collapsed": len(fell),
            "pinned_rate": hits["pinned"] / max(n["pinned"], 1), "other_rate": hits["other"] / max(n["other"], 1)}
