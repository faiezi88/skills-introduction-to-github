"""What may happen next, as odds; and the record that shows whether those odds were any good.

The odds come from counting: data/paths.npz holds what thousands of past screened stocks did over their next 20
sessions, measured in their own daily volatility (see backtest/paths.py). Scaled to one stock, they give a price range
and the chance of reaching the buy point or the stop. On 2022-2026 prices those two held up well, but nothing on the
chart said reliably whether a stock would rise or fall, so the odds shown are the plain count. What the signs would
say instead (`p`) is saved beside it (`base`), to find out whether they ever do better.

The record, in a private folder (never in this public repository):
  calls.jsonl    one line per prediction, only ever added to
  results.jsonl  one line per finished prediction, with the likely reason it was right or wrong
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.paths import FILE, SCALE, STEPS, volatility
from .config import MARKETS

log = logging.getLogger(__name__)
HORIZONS = (5, 20)
RANGE = (0.1, 0.9)        # 80% of past paths ended inside
ENOUGH = 50               # finished predictions before anyone may propose a rule change (agreed 2026-12-29)
ENOUGH_BLOCKS = 8         # and spread over this many separate periods, because one good week lifts every stock at once
LATE_DAYS = 12            # days after the due date before a call without prices is closed as unscored
VERSION = "signs-1"       # change it when the signs or the odds change, so the old and new calls stay apart
CRYPTO = {"BTC/MYR": "BTC-USD", "BTC-MYR": "BTC-USD"}


# ---------------------------------------------------------------- odds
@lru_cache(maxsize=1)
def _library() -> dict[str, tuple[np.ndarray, list[int], np.ndarray]]:
    """{history: (sampled paths, [cases, first year, last year], share of all cases that rose, per step)}"""
    with np.load(FILE) as f:
        return {k: (f[k] / SCALE, f[f"{k}:total"].tolist(), f[f"{k}:rose"]) for k in f.files if ":" not in k}


def _history_of(market: str, symbol: str) -> str:
    symbol = CRYPTO.get(symbol, symbol)
    return symbol if symbol in _library() else market


def base_rate(market: str, symbol: str, horizon: int) -> float:
    """The simple guess: how often past cases like this one closed higher after `horizon` sessions."""
    return float(_library()[_history_of(market, symbol)][2][horizon - 1])


def scaled_paths(market: str, symbol: str, vol: float) -> np.ndarray:
    """Past paths as price ratios for a stock with this daily volatility."""
    return np.exp(_library()[_history_of(market, symbol)][0] * vol)


def first_touch(paths: np.ndarray, upper: float | None, lower: float | None) -> tuple[np.ndarray, np.ndarray]:
    """For each path: did a close reach `upper` before `lower`, and the other way round? (levels as price ratios)"""
    never = paths.shape[1] + 1

    def when(hit):
        return np.where(hit.any(axis=1), hit.argmax(axis=1), never)

    up = when(paths >= upper * (1 - 1e-6)) if upper else np.full(len(paths), never)
    down = when(paths <= lower * (1 + 1e-6)) if lower else np.full(len(paths), never)
    return up < down, down < up


def market_call(df: pd.DataFrame, market: str, symbol: str, made: str | None = None, horizon: int = 5) -> dict | None:
    """A plain base-rate prediction for an index, Bitcoin (BTC-USD) or a stock, or None without enough prices."""
    if df is None or len(df) < 70 or not 1 <= horizon <= STEPS:
        return None
    close = df["Close"].dropna()
    if made:
        close = close.loc[:made]
    vol = float(volatility(close).iloc[-1]) if len(close) > 60 else float("nan")
    if not np.isfinite(vol) or vol <= 0:
        return None
    start, day = float(close.iloc[-1]), close.index[-1].date().isoformat()
    ends = scaled_paths(market, symbol, vol)[:, horizon - 1] * start
    p = round(base_rate(market, symbol, horizon), 3)
    total, first, last = _library()[_history_of(market, symbol)][1]
    return {"id": call_id(day, market, symbol, horizon), "made": day, "market": market, "symbol": symbol,
            "horizon": horizon, "start": round(start, 4), "p": p, "base": p,
            "low": round(float(np.quantile(ends, RANGE[0])), 4), "high": round(float(np.quantile(ends, RANGE[1])), 4),
            "vol": round(vol, 5), "cases": int(total), "years": [int(first), int(last)], "by": "base rate"}


def call_id(made: str, market: str, symbol: str, horizon: int) -> str:
    return f"{made}-{market}-{symbol}-{horizon}"


# ---------------------------------------------------------------- the record
def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _append(path: Path, rows: list[dict]) -> None:
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows))


def load_calls(folder: Path) -> list[dict]:
    """The first line of an id counts. A later line with the same id would be an edit, so it is ignored."""
    out: dict[str, dict] = {}
    for c in _read(Path(folder) / "calls.jsonl"):
        out.setdefault(c["id"], c)
    return list(out.values())


def load_results(folder: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in _read(Path(folder) / "results.jsonl"):
        out.setdefault(r["id"], r)
    return out


def record_calls(calls: list[dict], folder: Path) -> list[dict]:
    """Add predictions and return the ones that were added.

    A stock with an unfinished call of the same length gets no second one: overlapping calls would count one price
    move several times. Running this twice adds nothing."""
    done = load_results(folder)
    old = load_calls(folder)
    ids = {c["id"] for c in old}
    waiting = {(c["symbol"], c["horizon"]) for c in old if c["id"] not in done}
    new = []
    for c in calls:
        key = (c["symbol"], c["horizon"])
        if c["id"] in ids or key in waiting:
            continue
        ids.add(c["id"])
        waiting.add(key)
        new.append(c | {"saved": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    _append(Path(folder) / "calls.jsonl", new)
    return new


# ---------------------------------------------------------------- scoring
def _pct(x: float) -> str:
    return f"{x:+.1%}"


def _day(d) -> str:
    return f"{d.day} {d:%b}"


def explain(call: dict, r: dict, bars: pd.DataFrame) -> list[str]:
    """Why it probably went that way, from prices and dates alone. News is for the weekly review."""
    out, h = [], call["horizon"]
    normal = call["vol"] * np.sqrt(h)
    ret, idx = r["ret"], r.get("idx")
    if abs(ret) < 0.5 * normal:
        out.append(f"The price moved only {_pct(ret)}, less than this stock's normal swing of about {normal:.0%}, "
                   "so up or down was mostly chance.")
    elif idx is not None and abs(idx) >= 0.01 and idx * ret > 0 and abs(idx) >= 0.4 * abs(ret):
        out.append(f"The whole market moved the same way ({_pct(idx)}) and explains much of it.")
    elif idx is not None:
        out.append(f"It was mainly the stock itself: {_pct(ret)} while its index moved {_pct(idx)}.")
    move = bars["Close"].pct_change().iloc[1:]
    if len(move) and abs(move).max() >= 3 * call["vol"]:
        day = abs(move).idxmax()
        out.append(f"The largest day was {_day(day)} ({_pct(float(move[day]))}). Look for news on that day.")
    due = call.get("results")
    if due and call["made"] < due <= r["end"]:
        out.append(f"Company results were expected on {_day(pd.Timestamp(due))}, inside this period.")
    if r.get("first") == "buy":
        vol50 = r.get("avgVolume")
        k = r["touched"]
        ratio = float(bars["Volume"].loc[k]) / vol50 if vol50 and bars["Volume"].loc[k] > 0 else None
        kept = r["close"] >= r["buy"]
        strong = "" if ratio is None else f" on {ratio:.1f}x normal volume" + ("" if ratio >= 1.4 else ", too little to confirm it")
        out.append(f"It closed above the buy point on {_day(pd.Timestamp(k))}{strong}, and "
                   + ("was still above it at the end." if kept else "fell back below it."))
    elif r.get("first") == "stop":
        out.append(f"It closed at or below {'the stop' if call.get('stopKind') == 'stop' else 'its support'} on "
                   f"{_day(pd.Timestamp(r['touched']))}, before reaching the buy point.")
    return out


def score(call: dict, df: pd.DataFrame | None, index: pd.DataFrame | None, today: pd.Timestamp) -> dict | None:
    """The result of one call, or None while it is still open."""
    made, h = pd.Timestamp(call["made"]), call["horizon"]
    out = {"id": call["id"], "made": call["made"], "market": call["market"], "symbol": call["symbol"], "horizon": h}
    if df is None or made not in df.index or df.index.get_loc(made) + h >= len(df):
        if today > made + pd.Timedelta(days=h * 1.5 + LATE_DAYS):
            return out | {"unscored": "No prices came for this period, for example a suspension."}
        return None
    i = df.index.get_loc(made)
    late = today > made + pd.Timedelta(days=h * 1.5 + LATE_DAYS)
    if index is not None and len(index) and index.index[-1] < df.index[i + h] and not late:
        return None                    # wait for the index price of that day
    bars = df.iloc[i:i + h + 1]
    first, last = float(bars["Close"].iloc[0]), float(bars["Close"].iloc[-1])
    k = first / call["start"]          # a dividend or split since then rescales the old prices
    r = out | {"end": bars.index[-1].date().isoformat(), "close": last, "ret": last / first - 1, "k": k,
               "up": bool(last > first * (1 + 1e-6)),
               "inRange": bool(call["low"] * k * (1 - 1e-6) <= last <= call["high"] * k * (1 + 1e-6))}
    if index is not None and len(index):
        c = index["Close"]
        a, b = c.loc[:made], c.loc[:bars.index[-1]]
        if len(a) and len(b):
            r["idx"] = float(b.iloc[-1] / a.iloc[-1] - 1)
            r["beat"] = bool(r["ret"] > r["idx"])
    r["brier"], r["brierBase"] = ((call[x] - r["up"]) ** 2 for x in ("p", "base"))
    if call.get("pBuy") is not None or call.get("pStop") is not None:
        buy, stop = (call[x] * k if call.get(x) else None for x in ("buy", "stop"))
        closes = bars["Close"].iloc[1:]
        up, down = first_touch(closes.to_numpy()[None, :], buy, stop)
        r["first"] = "buy" if up[0] else "stop" if down[0] else "neither"
        r["buy"] = buy
        if r["first"] != "neither":
            hit = closes >= buy * (1 - 1e-6) if up[0] else closes <= stop * (1 + 1e-6)
            r["touched"] = closes.index[int(hit.to_numpy().argmax())].date().isoformat()
    r["avgVolume"] = float(df["Volume"].iloc[max(0, i - 49):i + 1].mean())   # today's shares, so a split can't distort it
    r["path"] = [round(float(x), 4) for x in bars["Close"]]
    r["why"] = explain(call, r, bars)
    return r


def score_due(folder: Path, frames: dict[str, pd.DataFrame], today: str | None = None) -> list[dict]:
    """Score every unfinished call whose symbol is in `frames`, save the results and return the new ones."""
    today = pd.Timestamp(today) if today else pd.Timestamp.now()
    done, new = load_results(folder), []
    for c in load_calls(folder):
        if c["id"] in done or c["symbol"] not in frames:
            continue
        spec = MARKETS.get(c["market"])
        index = frames.get(spec.index_symbol) if spec and c["market"] != "crypto" and c["symbol"] != spec.index_symbol else None
        r = score(c, frames[c["symbol"]], index, today)
        if r:
            new.append(json.loads(json.dumps(r | {"scored": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                             default=lambda x: x.item())))
    _append(Path(folder) / "results.jsonl", new)
    return new


def finished(folder: Path) -> list[dict]:
    """Calls joined with their results, oldest first."""
    calls = {c["id"]: c for c in load_calls(folder)}
    rows = [calls[i] | r for i, r in load_results(folder).items() if i in calls and "ret" in r]
    return sorted(rows, key=lambda r: (r["end"], r["id"]))


# ---------------------------------------------------------------- lessons
def block(r: dict) -> int:
    """The period a call belongs to. A period is as long as the call: one week for 5 sessions, four for 20."""
    long = max(1, -(-r.get("horizon", 5) // 5))
    return (pd.Timestamp(r["made"]) - pd.Timestamp("2024-01-01")).days // (7 * long)


def periods(rows: list[dict]) -> int:
    return len({block(r) for r in rows})


def ready(rows: list[dict]) -> bool:
    return len(rows) >= ENOUGH and periods(rows) >= ENOUGH_BLOCKS


def _mean(rows: list[dict], key: str) -> float | None:
    v = [float(r[key]) for r in rows if r.get(key) is not None]
    return sum(v) / len(v) if v else None


def gap(rows: list[dict], diffs: list[float], sure: float = 1.96) -> tuple[float, float]:
    """(average difference, its margin). Calls of one period move together, so the margin counts periods, not calls.

    `sure` 1.96 is 95%. Few periods need a wider margin (Student's t). A call made late in one period ends in the next,
    so neighbours are not fully separate; the factor 1.25 allows for that."""
    d = pd.Series(diffs, dtype=float)
    by = (d - d.mean()).groupby([block(r) for r in rows]).sum()
    n = len(by)
    if n < 2:
        return float(d.mean()), float("inf")
    t = sure * (1 + 1.45 / (n - 1))
    return float(d.mean()), 1.25 * t * float(np.sqrt((by ** 2).sum() * n / (n - 1))) / len(d)


def summarise(rows: list[dict]) -> dict:
    """Counts for one group of finished calls, always next to the simple guess."""
    s = {"n": len(rows), "periods": periods(rows), "up": _mean(rows, "up"), "p": _mean(rows, "p"), "base": _mean(rows, "base"),
         "brier": _mean(rows, "brier"), "brierBase": _mean(rows, "brierBase"), "inRange": _mean(rows, "inRange"),
         "beat": _mean(rows, "beat"), "ret": _mean(rows, "ret"), "idx": _mean(rows, "idx")}
    touch = [r for r in rows if r.get("pBuy") is not None and r.get("first")]
    if touch:
        s |= {"buyN": len(touch), "pBuy": _mean(touch, "pBuy"),
              "bought": sum(r["first"] == "buy" for r in touch) / len(touch)}
    s["ready"] = ready(rows)
    return s


def groups(rows: list[dict]) -> dict[str, list[dict]]:
    """The finished calls sorted by what was said about them, to see which signs helped."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        keys = [r["lean"]] if r.get("lean") else []
        keys += [f"Pattern: {r['pattern']}"] if r.get("pattern") else []
        keys += [f"We suggested: {r['suggest']}"] if r.get("suggest") in ("buy", "watch") else []
        for k in keys + [t for t, _ in r.get("points") or []]:
            out.setdefault(k, []).append(r)
    return out


def lesson(name: str, rows: list[dict], everyone: list[dict]) -> dict:
    """How the stocks with one sign did against the listed stocks without it in the same period.

    Comparing within a period takes the market out. About twenty signs are judged at once, so the margin is 99.7%,
    not 95%: otherwise one of them would look useful by luck."""
    having = {r["id"] for r in rows}
    others: dict[int, list[float]] = {}
    for r in everyone:
        if r["id"] not in having:
            others.setdefault(block(r), []).append(r["ret"])
    pairs = [(r, r["ret"] - sum(o) / len(o)) for r in rows if (o := others.get(block(r)))]
    out = {"name": name, "n": len(rows), "up": _mean(rows, "up"), "base": _mean(rows, "base"), "against": None}
    if not pairs:
        return out | {"verdict": "nothing to compare with yet, every listed stock had it"}
    compared, diffs = zip(*pairs)
    out["against"], margin = gap(list(compared), list(diffs), sure=3.0)
    if len(pairs) < ENOUGH:
        verdict = f"too early, {len(pairs)} of {ENOUGH} compared"
    elif periods(compared) < ENOUGH_BLOCKS:
        verdict = f"too early, {periods(compared)} of {ENOUGH_BLOCKS} periods"
    elif abs(out["against"]) <= margin:
        verdict = "no clear difference from stocks without it"
    else:
        verdict = "did better than stocks without it" if out["against"] > 0 else "did worse than stocks without it"
    return out | {"verdict": verdict}


def scorecard(folder: Path, market: str | None = None) -> dict:
    """Everything the app and the weekly review show about past predictions."""
    rows = [r for r in finished(folder) if market in (None, r["market"])]
    stocks = [r for r in rows if r.get("points") is not None]     # the bot's outlook for an index is kept apart
    results = load_results(folder)
    calls = [c for c in load_calls(folder) if market in (None, c["market"])]
    out = {"finished": len(rows), "open": sum(c["id"] not in results for c in calls),
           "unscored": sum("unscored" in results.get(c["id"], {}) for c in calls),
           "enough": ENOUGH, "enoughPeriods": ENOUGH_BLOCKS, "horizons": {}, "outlook": {}, "lessons": []}
    for h in HORIZONS:
        mine = [r for r in stocks if r["horizon"] == h]
        if mine:
            out["horizons"][str(h)] = summarise(mine) | {"verdict": verdict(mine)}
    for h in sorted({r["horizon"] for r in rows if r.get("points") is None}):
        out["outlook"][str(h)] = summarise([r for r in rows if r.get("points") is None and r["horizon"] == h])
    week = [r for r in stocks if r["horizon"] == HORIZONS[0]]
    skipped = [r for r in week if r.get("suggest") == "skip"]      # our suggestions are compared with these alone
    out["lessons"] = sorted((lesson(k, v, v + skipped if k.startswith("We suggested") else week) for k, v in groups(week).items()),
                            key=lambda x: (not x["name"].startswith("We suggested"), -x["n"]))
    return out


def verdict(rows: list[dict]) -> str:
    """Do the signs say more than the simple guess? Says so only with enough finished predictions."""
    if not ready(rows):
        return (f"Too early to judge: {len(rows)} of {ENOUGH} finished predictions, "
                f"from {periods(rows)} of {ENOUGH_BLOCKS} separate periods. No rule changes yet.")
    better, margin = gap(rows, [r["brierBase"] - r["brier"] for r in rows])
    if abs(better) <= margin:
        return "No clear difference between the signs and the simple guess."
    return "The signs beat the simple guess." if better > 0 else "The simple guess did better than the signs."


def lookback(folder: Path, symbol: str, limit: int = 5) -> list[dict]:
    """Earlier finished calls on this stock, newest first, so today's analysis starts from them."""
    rows = [r for r in finished(folder) if r["symbol"] == symbol]
    return [{k: r.get(k) for k in ("made", "end", "horizon", "p", "base", "lean", "pattern", "ret", "idx", "up", "inRange", "first", "why")}
            for r in reversed(rows[-limit:])]


def review(folder: Path) -> str:
    """The weekly review as text."""
    lines = []
    for market in MARKETS:
        s = scorecard(folder, market)
        if not s["finished"] and not s["open"]:
            continue
        lines.append(f"{MARKETS[market].name}: {s['finished']} finished, {s['open']} open"
                     + (f", {s['unscored']} could not be scored" if s["unscored"] else ""))
        for h, x in s["horizons"].items():
            lines.append(f"  {h} sessions, {x['n']} calls: rose {x['up']:.0%} (the signs said {x['p']:.0%}, simple guess {x['base']:.0%}); "
                         f"inside the 80% range {x['inRange']:.0%}"
                         + (f"; beat the index {x['beat']:.0%}" if x["beat"] is not None else "")
                         + (f"; reached the buy point first {x['bought']:.0%} (we said {x['pBuy']:.0%})" if "bought" in x else ""))
            lines.append(f"    Error score of the signs {x['brier']:.3f}, simple guess {x['brierBase']:.3f} (lower is better). {x['verdict']}")
        for h, x in s["outlook"].items():
            lines.append(f"  Index outlook, {h} session(s), {x['n']} calls: rose {x['up']:.0%}, we said {x['p']:.0%}; "
                         f"inside the 80% range {x['inRange']:.0%}")
        for x in s["lessons"][:12]:
            lines.append(f"    {x['name']}: {x['n']} calls, rose {x['up']:.0%}"
                         + (f", {x['against']:+.1%} against the others" if x["against"] is not None else "") + f" ({x['verdict']})")
    recent = [r for r in finished(folder) if r.get("points") is not None
              and pd.Timestamp(r["scored"]) >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)]
    far = sorted(recent, key=lambda r: -abs(r["ret"]) / (r["vol"] * r["horizon"] ** 0.5))[:5]
    if far:
        lines.append("Largest surprises scored in the last 7 days:")
        for r in far:
            lines.append(f"  {r['symbol']} {r.get('name', '')}, called {r['made']} for {r['horizon']} sessions, "
                         f"{r['base']:.0%} chance of a rise: {_pct(r['ret'])} by {r['end']}. {' '.join(r['why'])}")
    return "\n".join(lines) or "No predictions have been saved yet."
