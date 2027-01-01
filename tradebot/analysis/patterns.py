"""Chart patterns, Japanese candlesticks and warnings, as remarks only.

Nothing here changes a proposal's score, action, entry, stop or size: on 2016-2026 prices these shapes gave no
reliable extra gain (see README). `strategy.proposals` and the Bursa paper test do not use this module.

How a buy point stays honest: the chart is walked day by day. On the day a pattern first fits, its buy point and
failure level are frozen, and every later day is judged against those. After a breakout, the same base can't return with
a higher buy point (see `_walk`). Each day uses only bars up to that day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SETTINGS
from .vcp import round_prices

FIRST = 130           # bars needed before the first pattern
NEAR = 0.95           # "near": within 5% below the buy point
CHASE = 1.05          # "passed": more than 5% above it
STRONG, VERY_STRONG = 1.4, 2.5   # volume against the 50 days before
CATCH_UP = 5          # strong volume may still confirm a weak breakout within this many sessions
AFTER, FAILED = 10, 5            # sessions a pattern is followed after a breakout, and is shown after failing
DISTRIBUTION = 5      # heavy falling days in 25 sessions
COARSE = 4            # an average day must span this many price steps before candles mean anything
CRYPTO_CANDLES = ("Hammer", "Bullish engulfing", "Bearish engulfing")   # no true open, so no gaps


# ---------------------------------------------------------------- helpers
def _price_steps(close: np.ndarray, market: str) -> np.ndarray:
    if market == "bursa":
        return np.select([close < 1, close < 10, close < 100], [0.005, 0.01, 0.02], 0.10)
    return np.full(len(close), 0.01)


def _shift(a: np.ndarray, k: int = 1) -> np.ndarray:
    return np.r_[np.full(k, np.nan), a[:-k]]


def _roll(a: np.ndarray, n: int, how: str) -> np.ndarray:
    return getattr(pd.Series(a).rolling(n), how)().to_numpy()


class Chart:
    """Plain arrays for one stock. `atr` and `vol50` on day T are averages of the days before T."""

    def __init__(self, df: pd.DataFrame, market: str):
        self.o, self.h, self.l, self.c, self.v = (df[k].to_numpy(float) for k in ("Open", "High", "Low", "Close", "Volume"))
        self.step = _price_steps(self.c, market)
        prev = _shift(self.c)
        tr = np.fmax(self.h - self.l, np.fmax(abs(self.h - prev), abs(self.l - prev)))
        self.atr = _shift(_roll(tr, 14, "mean"))
        self.vol50 = _shift(_roll(self.v, 50, "mean"))
        self.ma50 = _roll(self.c, 50, "mean")
        with np.errstate(divide="ignore", invalid="ignore"):
            self.vol = np.where(self.vol50 > 0, self.v / self.vol50, np.nan)


def _rose(x: Chart, start: int, high: float) -> bool:
    """Up at least 30% into the start of the base, from the low of the 120 bars before it."""
    before = x.l[max(0, start - 120):start + 1]
    return len(before) > 20 and high >= 1.3 * before.min()


# ---------------------------------------------------------------- the five patterns
# Each takes the chart, the last known day T and the first bar a pattern may start on,
# and returns (first bar, buy point, failure level, last bar it may still break out on) or None.
def _flat_base(x: Chart, T: int, floor: int):
    if x.c[T - 9:T + 1].max() / x.c[T - 9:T + 1].min() - 1 > 0.06:
        return None
    a = max(floor, T - 64)
    top = np.maximum.accumulate(x.h[a:T + 1][::-1])
    bottom = np.minimum.accumulate(x.l[a:T + 1][::-1])
    fits = np.flatnonzero(1 - bottom / top <= 0.15)
    if not len(fits):
        return None
    pivot = top[fits[-1]]
    a = T - fits[-1]
    a += int(np.argmax(x.h[a:T + 1] >= 0.97 * pivot))   # the climb up to the base is not part of it
    if T - a + 1 < 25 or not _rose(x, a, pivot):
        return None
    if pivot < 0.95 * x.h[max(0, T - 251):T + 1].max():   # a flat stretch lower down is the bottom of something else
        return None
    return a, pivot, x.l[a:T + 1].min(), a + 65


def _vcp(x: Chart, T: int, floor: int):
    """Stricter than vcp.detect_vcp: every pullback at most 0.8x the one before, and only finished swings count."""
    a = max(floor, T - 99)
    if T - a < 15:
        return None
    s = a + int(x.h[a:T].argmax())              # today may already be the breakout
    if T - s < 14 or not _rose(x, s, x.h[s]):
        return None
    swing = max(0.03, 1.5 * x.atr[T] / x.c[T], 3 * x.step[T] / x.c[T])
    pulls, hi, lo, falling = [], s, s, True
    for i in range(s + 1, T + 1):
        if falling:
            if x.l[i] <= x.l[lo]:
                lo = i
            elif x.h[i] >= x.l[lo] * (1 + swing):
                if x.l[lo] <= x.h[hi] * (1 - swing):
                    pulls.append((hi, lo))
                    falling, hi = False, i
                elif x.h[i] >= x.h[hi]:
                    hi = lo = i
        elif x.h[i] >= x.h[hi]:
            hi = i
        elif x.l[i] <= x.h[hi] * (1 - swing):
            falling, lo = True, i
    if not 2 <= len(pulls) <= 6:
        return None
    depths = [1 - x.l[b] / x.h[t] for t, b in pulls]
    (t0, b0), (t1, b1) = pulls[0], pulls[-1]
    if depths[0] > 0.35 or depths[-1] > 0.10 or any(d > 0.8 * p for p, d in zip(depths, depths[1:])):
        return None
    if T - t1 < 5 or x.l[t1:T + 1].min() < x.l[b1] or x.v[t1:b1 + 1].mean() >= x.v[t0:b0 + 1].mean():
        return None
    if T > b1 and x.c[b1:T].max() > x.h[t1]:      # broke out before the pattern could be named: too late to call it
        return None
    return s, x.h[t1], x.l[b1], s + 100


def _cup_with_handle(x: Chart, T: int, floor: int):
    for r in range(T - 5, T - 26, -1):       # r: the right rim, where the handle starts
        if r - 35 < floor:
            return None
        rim = x.h[r]
        low = x.l[r + 1:T + 1].min()
        if rim < x.h[r - 5:T + 1].max() or 1 - low / rim > 0.12:
            continue
        a = max(floor, r - 325)
        left = x.h[a:r]
        highest_after = np.r_[np.maximum.accumulate(left[::-1])[::-1][1:], 0]
        for i in np.flatnonzero((left >= highest_after) & (left >= rim / 1.05) & (left <= rim / 0.9))[::-1]:
            p, top = a + i, left[i]
            bottom = x.l[p:r + 1].min()
            if r - p < 35 or not 0.12 <= 1 - bottom / top <= 0.35:
                continue
            # A straight V spends a third of its days in the lowest third. A rounded bottom spends more.
            if (x.c[p:r + 1] <= bottom + (top - bottom) / 3).mean() < 0.4 or low < (top + bottom) / 2:
                continue
            if x.v[r + 1:T + 1].mean() < x.v[p:r + 1].mean() and _rose(x, p, top):
                return p, rim, low, r + 25
    return None


def _double_bottom(x: Chart, T: int, floor: int):
    b = T - 39 + int(x.l[T - 39:T + 1].argmin())
    if T - b < 3:
        return None
    for a in range(b - 15, max(floor, T - 149) + 7, -1):
        if abs(x.l[b] / x.l[a] - 1) > 0.05 or x.l[a] > x.l[a - 7:a + 8].min():
            continue
        s = max(floor, T - 149)
        s += int(x.h[s:a].argmax())
        top, middle, bottom = x.h[s], x.h[a:b].max(), min(x.l[a], x.l[b])
        if T - s < 34 or x.l[a:b + 1].min() < bottom or not 0.15 <= 1 - bottom / top <= 0.35:
            continue
        if 1.08 * max(x.l[a], x.l[b]) <= middle <= top and x.h[b:T + 1].max() <= middle and _rose(x, s, top):
            return s, middle, x.l[b], s + 150
    return None


def _high_tight_flag(x: Chart, T: int, floor: int):
    for a in range(max(floor, T - 25, 40), T - 9):   # longest flag first, so its top is the buy point
        top = x.h[a]
        if top >= x.h[a:T + 1].max() and top >= 1.9 * x.l[a - 40:a].min() and 1 - x.l[a:T + 1].min() / top <= 0.25:
            return a, top, x.l[a:T + 1].min(), a + 25
    return None


PATTERNS = {"Flat base": _flat_base, "VCP": _vcp, "Cup with handle": _cup_with_handle,
            "Double bottom": _double_bottom, "High tight flag": _high_tight_flag}
STAGES = ("confirmed", "weak", "fell back", "passed", "near", "forming", "failed")


# ---------------------------------------------------------------- the day-by-day walk
def _next_stage(x: Chart, T: int, p: dict) -> str | None:
    """The stage of an already found pattern after day T, or None once it is over."""
    c, pivot = x.c[T], p["pivot"]
    if p["stage"] == "failed":
        return "failed" if T - p["end"] < FAILED else None
    if p["out"] is None:
        if c < p["fail"]:
            p["end"] = T
            return "failed"
        if c > pivot and c - pivot >= max(0.001 * pivot, x.step[T]) - 1e-9:
            p["out"], p["vol"] = T, x.vol[T]
            p["first"] = "confirmed" if x.vol[T] >= STRONG else "weak"
            if p["first"] == "confirmed" and c <= CHASE * pivot:
                p["confirmed"] = T
        elif T >= p["last"]:
            return None
        else:
            return "near" if c >= NEAR * pivot else "forming"
    if T - p["out"] > AFTER:
        return None
    if p["first"] == "weak" and T - p["out"] <= CATCH_UP and pivot < c <= CHASE * pivot and c > x.c[T - 1] and x.vol[T] >= STRONG:
        p.update(first="confirmed", confirmed=T, vol=x.vol[T])
    if c < p["fail"]:
        p["end"] = T
        return "failed"
    if c > CHASE * pivot:
        return "passed"
    return "fell back" if c < pivot - x.atr[T] else p["first"]


def _walk(x: Chart, start: int = FIRST) -> dict[str, dict]:
    active: dict[str, dict] = {}
    breakouts: list[tuple[int, float]] = []   # (day, buy point)
    failed: dict[str, int] = {}               # a failed pattern can't return: the next one must start after that day
    for T in range(start, len(x.c)):
        for name in list(active):
            active[name]["stage"] = _next_stage(x, T, active[name])
            if active[name]["end"] == T:
                failed[name] = T
            if active[name]["stage"] is None:
                del active[name]
            elif active[name]["out"] == T:
                breakouts.append((T, active[name]["pivot"]))
        for name, detect in PATTERNS.items():
            if name in active:
                continue
            # A cup or double bottom may hold a smaller breakout from far below its own buy point. The others may not.
            large = detect in (_cup_with_handle, _double_bottom)
            floor = max(breakouts[-1][0] if breakouts and not large else 0, failed.get(name, -1) + 1)
            hit = detect(x, T, floor) if T - floor >= 10 else None
            if hit and not (large and any(d >= hit[0] and p >= 0.9 * hit[1] for d, p in breakouts)):
                active[name] = {"start": hit[0], "pivot": float(hit[1]), "fail": float(hit[2]), "last": hit[3], "found": T,
                                "out": None, "end": None, "confirmed": None, "stage": "forming"}
                active[name]["stage"] = _next_stage(x, T, active[name])
                if active[name]["stage"] is None:
                    del active[name]
                elif active[name]["out"] == T:
                    breakouts.append((T, active[name]["pivot"]))
    return active


def found(df: pd.DataFrame, market: str) -> dict[str, dict]:
    """Every pattern in play on the last day: {name: {"stage", "pivot", "fail", "start", "found", "out", ...}}."""
    return _walk(Chart(round_prices(df), market)) if len(df) > FIRST else {}


# ---------------------------------------------------------------- candlesticks
def _candles(x: Chart, market: str, pivot: float | None) -> list[dict]:
    """Candles of the last two days that stand in the right place. One that failed to confirm is dropped.
    "new" marks the day of confirmation, so the log counts each candle once."""
    o, h, l, c, step, atr = x.o, x.h, x.l, x.c, x.step, x.atr
    e = 1e-6 * c
    o1, h1, l1, c1 = (_shift(a) for a in (o, h, l, c))
    size, body = h - l, abs(c - o)
    below, above = np.minimum(o, c) - l, h - np.maximum(o, c)
    wide = size >= np.maximum(0.8 * atr, COARSE * step) - e
    large = body >= np.maximum(0.6 * atr, 3 * step) - e
    large1 = _shift(large.astype(float)) == 1
    support = ((abs(l - x.ma50) <= 0.5 * atr) | (abs(l - _shift(_roll(l, 20, "min"))) <= 0.5 * atr)) \
        & (l <= 0.97 * _roll(h, 10, "max"))
    stretched = c > 1.15 * x.ma50
    star = (_shift(large.astype(float), 2) == 1) & (_shift(c, 2) < _shift(o, 2)) & (_shift(body) <= 0.3 * atr) \
        & (c > (_shift(o, 2) + _shift(c, 2)) / 2) & (c > o)
    inside = (h <= h1 + e) & (l >= l1 - e) & (size <= 0.6 * atr)
    at_pivot = (c >= NEAR * pivot) & (c <= pivot) if pivot else np.zeros(len(c), bool)
    up, down, none = c > c1, c < c1, np.zeros(len(c), bool)
    # name: (bias, shape in its place, confirmed the same day, confirmed by the next day)
    table = {
        "Hammer": ("bullish", wide & (below >= 2 * body) & (below >= 0.6 * size) & (above <= 0.15 * size) & support,
                   none, c > h1),
        "Bullish engulfing": ("bullish", wide & large & (c > o) & (c1 < o1) & (c >= o1 + step - e) & (o <= c1 - step + e)
                              & support, x.vol >= 1.2, up),
        "Piercing line": ("bullish", wide & large1 & (c1 < o1) & (o < c1 - e) & (c > (c1 + o1) / 2) & (c < o1) & support,
                          none, up),
        "Morning star": ("bullish", star & (support | (_shift(support.astype(float)) == 1)), ~none, ~none),
        "Tight inside day": ("neutral", inside & at_pivot, none, none),
        "Bearish engulfing": ("bearish", wide & large & (c < o) & (c1 > o1) & (c <= o1 - step + e) & (o >= c1 + step - e)
                              & stretched, none, down),
        "Shooting star": ("bearish", wide & (above >= 2 * body) & (above >= 0.6 * size) & (below <= 0.15 * size) & stretched,
                          none, c < l1),
    }
    out = []
    T = len(c) - 1
    for name, (bias, shape, same_day, next_day) in table.items():
        if market == "crypto" and name not in CRYPTO_CANDLES:
            continue
        if shape[T]:
            out.append({"name": name, "bias": bias, "today": True, "confirmed": bool(same_day[T]),
                        "new": bool(same_day[T])})
        elif shape[T - 1] and bias != "neutral" and (same_day[T - 1] or next_day[T]):
            out.append({"name": name, "bias": bias, "today": False, "confirmed": True, "new": not same_day[T - 1]})
    return out


# ---------------------------------------------------------------- warnings for stocks you hold
def _head_and_shoulders(x: Chart) -> bool:
    """Closed 1% below the neckline within the last 5 sessions."""
    T = len(x.c) - 1
    a = T - 129
    if a < 0:
        return False
    swing = max(0.05, 2 * x.atr[T] / x.c[T])
    turns, hi, lo, rising = [], a, a, True
    for i in range(a + 1, T + 1):
        if rising:
            if x.h[i] >= x.h[hi]:
                hi = i
            elif x.l[i] <= x.h[hi] * (1 - swing):
                turns.append(hi)
                rising, lo = False, i
        elif x.l[i] <= x.l[lo]:
            lo = i
        elif x.h[i] >= x.l[lo] * (1 + swing):
            turns.append(lo)
            rising, hi = True, i
    if len(turns) < 5 or rising:         # high, low, high, low, high, and now falling
        return False
    left, n1, head, n2, right = turns[-5:]
    shoulders = sorted((x.h[left], x.h[right]))
    if T - left < 34 or x.h[head] < 1.05 * shoulders[1] or shoulders[1] > 1.05 * shoulders[0]:
        return False
    line = x.l[n1] + (x.l[n2] - x.l[n1]) * (np.arange(len(x.c)) - n1) / (n2 - n1)
    broken = x.c < 0.99 * line
    return bool(broken[T] and not broken[right:T - 4].any())


def _warnings(x: Chart, market: str) -> list[str]:
    out, T = [], len(x.c) - 1
    if T < 60:
        return out
    size = x.h - x.l
    if (x.c[T] >= 1.25 * x.c[T - 15:T].min() and x.c[T] > 1.25 * x.ma50[T]
            and (size[T] >= size[T - 59:T + 1].max() or x.v[T] >= x.v[T - 59:T + 1].max() > 0)):
        out.append("Climax run: a very fast rise with the widest or busiest day in 60. Such moves often end soon after.")
    # O'Neil's 0.2% rule is meant for an index. A stock does that on most weeks, so ask for a real fall on real volume.
    fall = _shift(x.c) - x.c
    heavy = int(((fall >= 0.5 * x.atr) & (x.v > _shift(x.v)) & (x.vol > 1))[-25:].sum())
    if heavy >= DISTRIBUTION:
        out.append(f"Distribution: {heavy} heavy falling days in the last 25 sessions, a sign that large holders are selling.")
    if _head_and_shoulders(x):
        out.append("Head and shoulders top: the price closed below the neckline.")
    if market != "crypto" and x.h[T] <= x.l[T - 1] - max(0.5 * x.atr[T], 2 * x.step[T]):
        out.append("Falling window: the price gapped down and did not trade back.")
    return out


# ---------------------------------------------------------------- what every chart shows, pattern or not
def _flat_gaps(x: Chart, T: int, span) -> list[str]:
    """The rules of `_flat_base` that the last 65 days do not meet."""
    a = max(0, T - 64)
    top = np.maximum.accumulate(x.h[a:T + 1][::-1])
    fits = np.flatnonzero(1 - np.minimum.accumulate(x.l[a:T + 1][::-1]) / top <= 0.15)
    if not len(fits):
        return ["the last day alone moved more than 15%"]
    pivot, a = top[fits[-1]], T - fits[-1]
    a += int(np.argmax(x.h[a:T + 1] >= 0.97 * pivot))
    out = []
    if T - a + 1 < 25:
        out.append(f"it needs at least {span(25)}")
    tight = x.c[T - 9:T + 1].max() / x.c[T - 9:T + 1].min() - 1
    if tight > 0.06:
        out.append(f"the last 10 closes must stay within 6%, and they moved {tight:.1%}")
    if not _rose(x, a, pivot):
        out.append("there was no rise of 30% before it")
    year = x.h[max(0, T - 251):T + 1].max()
    if pivot < 0.95 * year:
        out.append(f"its top must be within 5% of the 52-week high, and it is {1 - pivot / year:.0%} below")
    return out


def _deep_gaps(x: Chart, T: int, s: int, top: float, low: float, span) -> list[str]:
    """What keeps a deeper pause from being a cup with handle or a double bottom. Empty when one of them does fit."""
    if _cup_with_handle(x, T, 0) or _double_bottom(x, T, 0):
        return []
    if T - s + 1 < 35:
        return [f"it needs at least {span(35)}"]
    out = []
    if x.h[max(s, T - 25):T + 1].max() < 0.9 * top:
        out.append("the price must first climb back to within 10% of the top")
    elif (x.c[s:T + 1] <= low + (top - low) / 3).mean() < 0.4:
        out.append("the bottom is too sharp for a cup, and the lows do not meet the double bottom rules")
    else:
        out.append("a handle, or a pair of lows, that meets the rules")
    if not _rose(x, s, top):
        out.append("there was no rise of 30% before it")
    return out


def _shape(x: Chart, market: str) -> dict:
    """The pause the price is in now, the closest pattern and what it lacks. A description, never a signal:
    only `_walk` decides that a pattern is complete."""
    def span(bars):        # the rules count bars, and Bitcoin has seven a week
        return f"{bars} days" if market == "crypto" else f"{bars // 5} week{'' if bars // 5 == 1 else 's'}"

    T = len(x.c) - 1
    for days in (252, 130, 65):       # the longest pause that is not too deep: an old crash must not hide a new base
        a = max(0, T - days + 1)
        high = a + int(x.h[a:].argmax())
        top = x.h[high]
        s = a + int(np.argmax(x.h[a:] >= 0.97 * top))      # the first day near the top, as in _flat_base
        n, low = T - s + 1, x.l[s:].min()
        depth, off = 1 - low / top, 1 - x.c[T] / top
        if depth <= 0.35:
            break
    out = {"closest": None, "start": None, "top": float(top), "low": float(low), "depth": float(depth)}
    if not np.isfinite(depth + off):
        return out | {"text": "The price data has gaps, so its shape can't be described today."}
    if T - high < 5 and n < 25:
        year = x.h[max(0, T - 251):].max()
        where = "its 52-week high" if top >= 0.95 * year else f"a recent high, {1 - top / year:.0%} below its 52-week high"
        return out | {"text": f"The price is at or near {where}, so there is no base yet. A flat base needs a pause of at least {span(25)}."}
    if depth > 0.35:
        return out | {"text": f"The price fell as much as {depth:.0%} from its recent top of {_money(top)}. These patterns allow at most 35%, so a new base must form first."}
    name, gaps = ("Flat base", _flat_gaps(x, T, span)) if depth <= 0.15 else \
        ("Cup with handle or double bottom", _deep_gaps(x, T, s, top, low, span))
    lacks = f"Missing: {'; '.join(gaps)}." if gaps else \
        "It has the right shape, but an earlier pattern here already broke out or failed, so a new base must form first."
    age = f"{span(n)} old" if n >= 5 else "a few days old"
    return out | {"closest": name, "start": s, "text":
                  f"Closest: {name[0].lower() + name[1:]}, {age} and {depth:.0%} deep. The price is {max(off, 0):.0%} below its top of {_money(top)}. {lacks}"}


def _last_candle(x: Chart) -> tuple[str, str]:
    """(name, what happened that day) of the last day, whatever its place in the chart."""
    o, h, l, c, o1, h1, l1, c1 = x.o[-1], x.h[-1], x.l[-1], x.c[-1], x.o[-2], x.h[-2], x.l[-2], x.c[-2]
    e, size, body, atr = 1e-6 * c, h - l, abs(c - o), x.atr[-1]
    below, above = min(o, c) - l, h - max(o, c)
    if size <= e:
        return "No movement", "it traded at one price"
    if body > e and abs(c1 - o1) > e and body > abs(c1 - o1) and max(o, c) >= max(o1, c1) - e and min(o, c) <= min(o1, c1) + e \
            and (c > o) != (c1 > o1) and size >= 0.8 * atr:
        return ("Bullish engulfing shape", "buyers took back more than the day before") if c > o else \
            ("Bearish engulfing shape", "sellers took back more than the day before")
    if h <= h1 + e and l >= l1 - e and size <= 0.6 * atr:
        return "Inside day", "a quiet day within the range of the day before"
    if below >= 2 * body and below >= 0.6 * size and above <= 0.15 * size:
        return "Hammer shape", "it fell during the day and recovered"
    if above >= 2 * body and above >= 0.6 * size and below <= 0.15 * size:
        return "Shooting star shape", "it rose during the day and fell back"
    if body <= 0.1 * size:
        return "Doji", "it closed about where it opened"
    way = "rising" if c > o else "falling"
    if body >= 0.6 * size and size >= atr:
        return f"Long {way} candle", "buyers were in control" if c > o else "sellers were in control"
    return f"Small {way} candle" if size < 0.6 * atr else f"Ordinary {way} candle", \
        "it closed above its open" if c > o else "it closed below its open"


# ---------------------------------------------------------------- the reading
def _leads(df: pd.DataFrame, index_close: pd.Series | None) -> bool:
    """The stock divided by its index is at a one-year high while the price itself is not."""
    if index_close is None or len(df) < 252:
        return False
    c = df["Close"].tail(252)
    ratio = c / index_close.reindex(df.index, method="ffill").tail(252)
    return bool(ratio.notna().all() and ratio.iloc[-1] >= ratio.max() and c.iloc[-1] < c.max())


def _tight_weeks(c: pd.Series, market: str) -> bool:
    """The last three finished weeks closed within 1.5% of each other."""
    last_day = 6 if market == "crypto" else 4      # Bitcoin's week ends on Sunday
    weeks = c.resample("W-SUN").last().dropna()
    if c.index[-1].weekday() < last_day:
        weeks = weeks.iloc[:-1]
    last = weeks.tail(3)
    return bool(len(last) == 3 and last.max() / last.min() - 1 <= 0.015)


def volume_grade(ratio: float | None) -> str | None:
    if ratio is None or not np.isfinite(ratio):
        return None
    return "very strong" if ratio >= VERY_STRONG else "strong" if ratio >= STRONG else "normal"


def _money(v: float) -> str:
    return f"{v:,.0f}" if v >= 1000 else f"{v:.3f}" if v < 1 else f"{v:.2f}"


def _sentence(r: dict, close: float) -> str:
    if r["pattern"] is None:
        return f"No complete pattern yet. {r['shape']['text']}"
    p, f, n = _money(r["pivot"]), _money(r["fail"]), r["pattern"]
    vol = f" on {r['volume']} volume" if r["volume"] else ""
    slipped = " The price is now just below it." if close < r["pivot"] else ""
    text = {
        "forming": f"{n}, still forming. Buy point {p}, fails below {f}.",
        "near": f"{n}, near its buy point of {p}. Fails below {f}.",
        "confirmed": f"{n}, broke out above {p}{vol}.{slipped} Fails below {f}.",
        "weak": f"{n}, rose above {p} but volume did not confirm it.{slipped} Fails below {f}.",
        "passed": f"{n}, already more than 5% above its buy point of {p}. Too late to buy this one.",
        "fell back": f"{n}, broke out above {p} and has fallen back below it. A remark, not a sell rule: "
                     "selling on this did badly in the past test.",
        "failed": f"{n} failed: the price closed below {f}.",
    }[r["stage"]]
    if r["stage"] in ("forming", "near", "confirmed", "weak") and r["fail"] < (1 - SETTINGS.max_stop_pct) * r["pivot"]:
        text += f" That is far away, so your {SETTINGS.max_stop_pct:.0%} maximum stop comes first."
    return text + (" High risk: this pattern is rare and moves fast." if n == "High tight flag" else "")


def read_chart(df: pd.DataFrame, market: str, index_close: pd.Series | None = None, held: bool = False) -> dict:
    """One plain reading of a daily chart. `df` must hold finished days only."""
    r = {"pattern": None, "stage": None, "pivot": None, "fail": None, "start": None, "found": None, "brokeOut": None, "confirmedOn": None,
         "volume": None, "also": [], "candles": [], "coarse": False, "rsLineHigh": False, "weeklyTight": False,
         "shape": None, "candle": None, "warnings": [], "text": []}
    if len(df) < FIRST:
        r["warnings"] = _warnings(Chart(round_prices(df), market), market) if held else []
        r["text"] = ["Not enough history to read the chart.", *r["warnings"]]
        return r
    df = round_prices(df)
    x = Chart(df, market)
    order = list(PATTERNS)
    ranked = sorted(_walk(x).items(), key=lambda kv: (STAGES.index(kv[1]["stage"]), order.index(kv[0])))
    if ranked:
        name, p = ranked[0]
        day = lambda i: None if i is None else df.index[i].date().isoformat()
        r.update(pattern=name, stage=p["stage"], pivot=p["pivot"], fail=p["fail"], start=day(p["start"]),
                 found=day(p["found"]), brokeOut=day(p["out"]), confirmedOn=day(p["confirmed"]), volume=volume_grade(p.get("vol")),
                 also=[n for n, q in ranked[1:] if q["stage"] != "failed"])
    r["coarse"] = bool(x.atr[-1] < COARSE * x.step[-1] - 1e-9)
    if not r["coarse"]:
        r["candles"] = _candles(x, market, r["pivot"] if r["stage"] in ("near", "forming") else None)
    if r["pattern"] is None or r["stage"] == "failed":
        r["shape"] = _shape(x, market)
        if r["shape"]["start"] is not None:
            r["shape"]["start"] = df.index[r["shape"]["start"]].date().isoformat()
    name, meaning = _last_candle(x)
    r["candle"] = {"name": name, "signal": any(k["today"] for k in r["candles"])}
    r["rsLineHigh"], r["weeklyTight"] = _leads(df, index_close), _tight_weeks(df["Close"], market)
    r["warnings"] = _warnings(x, market) if held else []

    text = [_sentence(r, float(x.c[-1]))]
    if r["stage"] == "failed":
        text.append(r["shape"]["text"])
    if r["also"]:
        text.append(f"Also fits: {', '.join(r['also'])}.")
    for k in r["candles"]:
        when = "today" if k["today"] else "yesterday"
        state = "" if k["bias"] == "neutral" else ", confirmed" if k["confirmed"] else ", not yet confirmed"
        text.append(f"{k['name']} {when} ({k['bias']}{state}).")
    if not r["candle"]["signal"]:
        why = "The price steps are too coarse to rely on it." if r["coarse"] else "Not a signal here."
        text.append(f"Latest candle: {name[0].lower() + name[1:]}, {meaning}. {why}")
    if r["rsLineHigh"]:
        text.append("Stronger than the index: its relative-strength line is at a one-year high before the price.")
    if r["weeklyTight"]:
        text.append("Three tight weekly closes, a sign of little selling.")
    r["text"] = text + r["warnings"]
    return r
