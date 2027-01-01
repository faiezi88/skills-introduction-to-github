"""Forward tests with pretend money: calm Bursa stocks that have risen the most, and cash in a weak market.

Every 21 trading days, after the close, take the calmer half of the traded stocks (one-year volatility). Then:
  * "calm": rank them by their rise from a year ago to a month ago. Hold 10, each until it leaves the first 20.
  * "sector": keep only the 3 sectors whose traded stocks rose most on average over 126 trading days (about six
    months), and rank by the stock's own rise over the same time. Hold 5, each until it leaves the first 10.
While the KLCI is under its 200-day average the account holds only cash. Orders fill at the next close.
Each rule needs its own STATE folder.

Each check is saved once in STATE/checks.csv and never recalculated, so later knowledge can't change what was
"decided". Trades are then worked out from real prices, in whole lots, with Moomoo MY's fees and one price step of
slippage. No orders are placed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest.data import load, split_at_errors
from .backtest.engine import tick
from .config import MARKETS
from .data.universe import load_sectors, load_universe
from .trading.fees import bursa_cost

CAPITAL = 10_000
EVERY = 21        # trading days between checks
RULES = {"calm": ("Calm-and-rising", 10), "sector": ("Calm leaders in leading sectors", 5)}  # name, stocks held
LEADING = 3        # sectors
SECTOR_MIN = 5     # a sector needs this many traded stocks to be ranked
COVERAGE = 0.9     # a check is saved for good, so this share of the list must have arrived
LOT = 100
CASH_RATE = 0.025      # a year, as in the backtest; a money market fund pays about this
INDEX_DIVIDENDS = 0.035  # a year, added to the KLCI, whose quoted level leaves dividends out
CHECK_COLS = ["day", "market_up", "rank", "symbol", "can_buy", "rise", "close"]


def piece(hist: dict, symbol: str, day: pd.Timestamp) -> str | None:
    """The part of a stock's history that covers `day` (split_at_errors names later parts 5182.KL#2)."""
    parts = [s for s in hist if s.split("#")[0] == symbol and hist[s].index[0] <= day]
    return max(parts, key=lambda s: hist[s].index[0], default=None)


def ranking(hist: dict[str, pd.DataFrame], index_df: pd.DataFrame, day: pd.Timestamp, rule: str = "calm",
            sectors: dict[str, str] | None = None) -> pd.DataFrame:
    """The stocks to hold or keep at the close of `day` (twice as many as are held), using nothing later."""
    keep, half_sector, half_rise = 2 * RULES[rule][1], [], []  # sector and rise of every traded stock
    spec = MARKETS["bursa"]
    days = index_df.loc[:day].index[-274:]
    rows = []
    for s in {s.split("#")[0] for s in hist}:
        name = piece(hist, s, day)
        d = hist[name].loc[:day] if name else None
        if d is None or len(d) < 127:
            continue
        d = d.reindex(days)
        close = d["Close"].ffill()
        if d["Close"].iloc[-5:].isna().all() or np.isnan(close.iloc[-127]):
            continue
        value = (d["SplitClose"] * d["Volume"]).iloc[-50:].mean()
        raw = d["Raw"].ffill().iloc[-1]
        if raw < spec.min_price or not value >= spec.min_avg_value / 2:  # a holding may fall to half the limit
            continue
        rise = close.iloc[-1] / close.iloc[-127] - 1
        if value >= spec.min_avg_value:
            half_sector.append((sectors or {}).get(s, ""))
            half_rise.append(rise)
        if len(close) < 253 or close.iloc[-253:].isna().any():
            continue
        rows.append({"symbol": s, "can_buy": value >= spec.min_avg_value, "close": raw,
                     "volatility": close.pct_change().iloc[-252:].std(),
                     "rise": close.iloc[-22] / close.iloc[-253] - 1 if rule == "calm" else rise})
    if not rows:
        return pd.DataFrame(columns=CHECK_COLS[2:])
    t = pd.DataFrame(rows).sort_values("symbol")
    t = t[t["volatility"].rank(pct=True) <= 0.5]
    if rule == "sector":
        by = pd.Series(half_rise).groupby(half_sector).agg(["mean", "size"]).drop("", errors="ignore")
        leaders = by.loc[by["size"] >= SECTOR_MIN, "mean"].nlargest(LEADING).index
        t = t[[sectors.get(s) in leaders for s in t["symbol"]]]
    t = t.sort_values("rise", ascending=False, kind="stable").head(keep)
    if t.empty:  # no calm stock in a leading sector: a check that buys nothing, and is saved as such
        return pd.DataFrame([[0, "none", False, 0.0, 0.0]], columns=CHECK_COLS[2:])
    return t.assign(rank=range(1, len(t) + 1))[CHECK_COLS[2:]]


def record_checks(state: Path, start: str | None, hist: dict, index_df: pd.DataFrame, rule: str = "calm",
                  sectors: dict[str, str] | None = None) -> tuple[dict, pd.DataFrame]:
    """Save every check that has come due since the last run. Returns (meta, all checks)."""
    meta_file, file = state / "meta.json", state / "checks.csv"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        if meta["rule"] != rule:
            raise SystemExit(f"{state} belongs to the rule '{meta['rule']}', not '{rule}'")
        old = [pd.read_csv(file, parse_dates=["day"], dtype={"symbol": str})]
    elif start:
        meta, old = {"rule": rule, "start": start, "checks": []}, []
    else:
        raise SystemExit("first run: pass --start")
    days = index_df.loc[meta["start"]:].index
    if not len(days):
        raise SystemExit("no finished session since the start day yet")
    if str(days[-1].date()) < meta.get("recorded_to", ""):
        raise SystemExit(f"the KLCI prices end on {days[-1].date()}, before the last run; try again later")
    if rule == "sector" and not sectors:
        raise SystemExit("data/universe/sectors.csv is missing or empty; nothing was saved")
    average = index_df["Close"].rolling(200).mean()
    new = []
    while True:
        last = meta["checks"][-1] if meta["checks"] else None
        due = days if last is None else days[days > last][EVERY - 1:]
        if not len(due):
            break
        day = due[0]
        up = bool(index_df.at[day, "Close"] > average[day])
        t = ranking(hist, index_df, day, rule, sectors)
        if t.empty:
            raise SystemExit(f"no stock could be ranked on {day.date()}; nothing was saved")
        new.append(t.assign(day=day, market_up=up)[CHECK_COLS])
        meta["checks"].append(str(day.date()))
    checks = pd.concat(old + new, ignore_index=True)
    meta["recorded_to"] = str(days[-1].date())
    state.mkdir(parents=True, exist_ok=True)
    if new:
        checks.to_csv(file, index=False)
    meta_file.write_text(json.dumps(meta))
    return meta, checks


def account(checks: pd.DataFrame, meta: dict, hist: dict, index_df: pd.DataFrame) -> dict:
    """Follow the saved checks through real closes."""
    days = index_df.loc[meta["checks"][0]:meta["recorded_to"]].index
    hold = RULES[meta["rule"]][1]
    plans = {d: g.sort_values("rank") for d, g in checks.groupby("day")}
    cash, interest, held, leaving, buys = float(CAPITAL), 0.0, {}, set(), []
    trades, curve = [], []

    def value(p, day):  # the adjusted price carries dividends, splits and bonus issues
        closes = hist[p["part"]]["Close"]
        return p["paid"] * closes.loc[:day].iloc[-1] / p["adjusted"]

    def traded(part, day):
        return day in hist[part].index and hist[part].at[day, "Volume"] > 0

    def note(s, p, day, got, reason):
        trades.append({"symbol": s, "buy_day": p["day"], "shares": p["shares"], "buy_price": p["price"],
                       "cost": p["cost"], "end_day": day, "proceeds": got, "pnl": got - p["cost"],
                       "ret": got / p["cost"] - 1, "reason": reason})

    for i, day in enumerate(days):
        if i:
            gain = cash * CASH_RATE / 252
            cash, interest = cash + gain, interest + gain
        for s in list(held):
            p = held[s]
            broken = piece(hist, s, day) != p["part"]  # a missed split at Yahoo: the last good price is the result
            if broken or (s in leaving and traded(p["part"], day)):
                v = value(p, day)
                raw = float(hist[p["part"]]["Raw"].loc[:day].iloc[-1])
                got = v - bursa_cost(v) - v * tick(raw, "bursa") / raw
                cash += got
                note(s, p, day, got, "price history broke, check by hand" if broken else "left the list")
                del held[s]
                leaving.discard(s)
        if buys:
            target = (cash + sum(value(p, day) for p in held.values())) / hold
            for s in buys:
                part = piece(hist, s, day)
                if len(held) >= hold or part is None or not traded(part, day):
                    continue
                price = float(hist[part].at[day, "Raw"])
                price += tick(price, "bursa")
                shares = int(round(min(target, cash) / price, 6) // LOT) * LOT
                while shares and shares * price + bursa_cost(shares * price) > cash:
                    shares -= LOT
                if not shares:
                    continue  # one lot costs more than one place in the account: take the next stock
                cost = shares * price + bursa_cost(shares * price)
                cash -= cost
                held[s] = {"part": part, "day": day, "shares": shares, "price": price, "cost": cost,
                           "paid": shares * float(hist[part].at[day, "Raw"]), "adjusted": hist[part].at[day, "Close"]}
            buys = []
        if day in plans:
            plan = plans[day]
            keep = list(plan["symbol"]) if plan["market_up"].iloc[0] else []
            leaving = {s for s in held if s not in keep}
            buys = [s for s, ok in zip(plan["symbol"], plan["can_buy"]) if ok and s in keep and s not in held]
        curve.append(cash + sum(value(p, day) for p in held.values()))
    for s, p in held.items():
        note(s, p, days[-1], value(p, days[-1]), "still open")
    k = index_df["Close"].reindex(days)
    index = CAPITAL * k / k.iloc[0] * (1 + INDEX_DIVIDENDS / 252) ** np.arange(len(days))
    return {"curve": pd.DataFrame({"equity": curve, "klci": index}, index=days), "cash": cash, "interest": interest,
            "trades": pd.DataFrame(trades, columns=["symbol", "buy_day", "shares", "buy_price", "cost", "end_day",
                                                    "proceeds", "pnl", "ret", "reason"]),
            "buying": buys, "selling": sorted(leaving)}


def report(r: dict, checks: pd.DataFrame, meta: dict, names: dict) -> str:
    curve, t = r["curve"], r["trades"]

    def line(label, x):
        fall = (x / x.cummax() - 1).min()
        return f"{label}: RM{x.iloc[-1]:,.2f} ({x.iloc[-1] / CAPITAL - 1:+.1%}), worst fall {fall:.1%}"

    done, name = t[t["reason"] != "still open"], RULES[meta["rule"]][0]
    up = bool(checks.loc[checks["day"] == checks["day"].max(), "market_up"].iloc[0])
    wait = EVERY - int((curve.index > meta["checks"][-1]).sum())
    lines = [f"{name} paper test, {meta['start']} to the close of {meta['recorded_to']}",
             line("This rule", curve["equity"]) + f", {len(done)} closed trades "
             f"({int((done['pnl'] > 0).sum())} won), {len(t) - len(done)} open, interest on cash RM{r['interest']:,.2f}",
             line("KLCI with dividends", curve["klci"]),
             f"Last check {meta['checks'][-1]}: KLCI {'above' if up else 'below'} its 200-day average, "
             f"{'stocks' if up else 'cash only'}. Next check in {wait} trading day{'s' if wait != 1 else ''}."]
    for label, todo in (("To sell at the next close", r["selling"]), ("To buy at the next close, best first", r["buying"])):
        if todo:
            lines.append(f"{label}: " + ", ".join(f"{s} {names.get(s, '')}".strip() for s in todo))
    for x in t.itertuples():
        what = "OPEN" if x.reason == "still open" else f"SOLD {x.end_day.date()} ({x.reason})"
        lines.append(f"  {what} {x.symbol} {names.get(x.symbol, '')}: bought {x.buy_day.date()}, {x.shares:,} shares at "
                     f"RM{x.buy_price:,.3f}, {x.pnl:+,.2f} ({x.ret:+.1%})")
    return "\n".join(lines)


def update(state: str | Path, start: str | None = None, rule: str = "calm") -> str:
    state = Path(state)
    meta_file = state / "meta.json"
    first = json.loads(meta_file.read_text())["start"] if meta_file.exists() else start
    if not first:
        raise SystemExit("first run: pass --start")
    since = (pd.Timestamp(first) - pd.DateOffset(months=25)).date().isoformat()
    symbol = MARKETS["bursa"].index_symbol
    index_df = load([symbol], since, fresh=True)[symbol]  # prepare() has dropped empty and repeated days
    uni = load_universe("bursa")
    hist = split_at_errors(load(list(uni["symbol"]), since, fresh=True))
    current = sum(d.index[-1] >= index_df.index[-1] for d in hist.values())
    if current < 0.5 * len(uni):
        raise SystemExit(f"only {current} stocks have prices for {index_df.index[-1].date()}; try again later")
    arrived = {s.split("#")[0] for s in hist}
    if len(arrived) < COVERAGE * len(uni):
        raise SystemExit(f"only {len(arrived)} of {len(uni)} stocks arrived; nothing was saved, try again later")
    if (state / "trades.csv").exists():
        t = pd.read_csv(state / "trades.csv", dtype={"symbol": str})
        gone = set(t["symbol"]) - arrived
        if gone:
            raise SystemExit(f"no prices for {', '.join(sorted(gone))}, which this account bought; try again later")
    meta, checks = record_checks(state, start, hist, index_df, rule, load_sectors() if rule == "sector" else None)
    r = account(checks, meta, hist, index_df)
    r["trades"].to_csv(state / "trades.csv", index=False)
    r["curve"].round(2).to_csv(state / "curve.csv", index_label="day")
    return report(r, checks, meta, dict(zip(uni["symbol"], uni["name"])))
