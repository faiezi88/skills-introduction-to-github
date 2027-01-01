"""Trade the replayed proposals through one account, with real order rules and costs.

A proposal made at a close becomes a buy-stop order for the next session only:
  * filled if the high reaches the entry, at the entry or the open if higher, plus slippage
  * skipped if it opens more than 5% above the entry ("don't chase")
  * stop-loss filled at the stop, or the open if it gaps lower, minus slippage
  * if one day touches both the stop and the target, the stop is assumed to come first
Slippage is one price step on Bursa and a share of the price in the US, where a 1 cent step is too kind.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import MARKETS
from ..strategy.proposals import round_tick, size_position
from ..trading.fees import bursa_cost, us_cost
from ..trading.limits import AccountState, DrawdownPause, Limits, check_limits


NOISE = 1e-6  # Yahoo's prices are only good to about 7 digits, so a low of 0.3900001 did touch a stop at 0.39


@dataclass(frozen=True)
class Rules:
    exit: str = "target"          # "target": stop or +20%.  "ma50": stop, or a close under the 50-day average
    market_filter: bool = True    # no new buys in a Correction, half size and half invested under pressure
    vcp_only: bool = False
    costs: bool = True
    us_slip: float = 0.0005       # US slippage per order, as a share of the price
    max_step: float = 0.0         # skip stocks where one Bursa price step is more than this share of the entry
    fail_days: int = 0            # sell at the next open after a close below the buy point in the first N sessions
    breakeven: float = 0.0        # after a close this far above the price paid, raise the stop to the price paid
    half_at_target: bool = False  # sell half at +20%, and the rest after a close under the 50-day average
    risk: float | None = None     # share of the account risked per trade, if not the normal setting
    cold_risk: float | None = None  # risk this instead while the last COLD_TRADES closed trades lost money overall
    overnight: bool = False       # place orders with only the cash and holdings of the previous close: no money from
    #                               today's sales, and no buying back a stock on the day it is sold
    max_held: int = 0             # no more than this many stocks at once, 0 for no limit. Every open order takes a
    #                               place, filled or not, because all of them could fill. Needs `overnight`
    max_invested: float = 1.0     # no new buys that would put more than this share of the account in stocks


COLD_TRADES = 10


COSTS = {"bursa": bursa_cost, "us": us_cost}


def tick(price: float, market: str) -> float:
    """One price step at this price. Yahoo's 3.1099991 means 3.11, so round first: unrounded, it counted as two steps."""
    price = round(price, 4)
    return round(round_tick(price + 1e-4, market, up=True) - round_tick(price, market, up=False), 4)


def _bars(df: pd.DataFrame) -> dict:
    """day -> (open, high, low, close, volume, 50-day average, quoted price / adjusted price)"""
    ma = df["Close"].rolling(50).mean()
    return dict(zip(df.index, zip(df["Open"], df["High"], df["Low"], df["Close"], df["Volume"], ma,
                                  df["Raw"] / df["Close"])))


def orders_by_day(market: str, proposals: pd.DataFrame, rules: Rules) -> dict:
    """day -> the buy setups the rules allow, best score first."""
    p = proposals[proposals["setup"]]
    if rules.vcp_only:
        p = p[p["vcp"]]
    if rules.max_step:
        p = p[[tick(e, market) / e <= rules.max_step for e in p["entry"]]]
    if rules.market_filter:
        p = p[p["status"] != "Correction"]
    return {d: g.sort_values("score", ascending=False).to_dict("records") for d, g in p.groupby("day")}


def run(market: str, hist: dict[str, pd.DataFrame], proposals: pd.DataFrame, statuses: dict,
        days: pd.DatetimeIndex, capital: float, rules: Rules = Rules(),
        limits: Limits | None = None, sectors: dict[str, str] | None = None, ready: dict | None = None,
        orders: dict | None = None) -> dict:
    """`limits` adds the portfolio limits: a buy that breaks one is skipped, as a refused order would be.

    `ready` holds _bars() per stock and `orders` holds orders_by_day(), so that many runs on the same prices and
    signals don't prepare them again.
    """
    if rules.max_held and not rules.overnight:
        raise ValueError("max_held needs overnight: places are counted at the previous close")
    lot = MARKETS[market].lot_size
    cost = COSTS[market] if rules.costs else (lambda value, shares, sell=False: 0.0)

    def slip(price):  # in the currency of the quoted price
        if not rules.costs:
            return 0.0
        return price * rules.us_slip if market == "us" else tick(price, market)

    bars, last_bar = {}, {}
    for s in proposals["symbol"].unique():
        last_bar[s] = hist[s].index[-1]
        bars[s] = ready[s] if ready else _bars(hist[s])
    by_day = orders if orders is not None else orders_by_day(market, proposals, rules)

    cash, open_pos, trades, curve = float(capital), {}, [], []
    last_close: dict[str, float] = {}
    last_k: dict[str, float] = {}  # quoted price / adjusted price
    pause = DrawdownPause(limits) if limits else None

    def sector(s):
        return (sectors or {}).get(s.split("#")[0])  # 5182.KL#2 is a later piece of 5182.KL

    def book(eq):
        """The account as known at the last close."""
        st = AccountState("", eq, pause.peak, sum(q["risk"] for q in open_pos.values()), {}, pause.until)
        for s, q in open_pos.items():
            if sector(s):
                st.sectors[sector(s)] = st.sectors.get(sector(s), 0.0) + q["units"] * last_close[s]
        return st

    def close_out(s, day, price, reason, k):
        """price is in adjusted units; k turns it into that day's quoted price."""
        nonlocal cash
        pos = open_pos.pop(s)
        value = pos["units"] * price
        fee = cost(value, pos["units"] / k, sell=True)
        cash += value - fee
        net = value - fee + pos["banked"] - pos["paid"]
        trades.append({"symbol": s, "signal": pos["signal"], "entry_day": pos["day"], "exit_day": day,
                       "entry": pos["price"], "exit": price, "value": pos["paid"], "pnl": net,
                       "ret": net / pos["paid"], "r": net / pos["risk"], "reason": reason,
                       "status": pos["status"], "vcp": pos["vcp"], "score": pos["score"]})

    def sell_half(s, day, price, k):
        """Half the position in whole lots. If it is too small to split, all of it is sold."""
        nonlocal cash
        pos = open_pos[s]
        shares = int(round(pos["units"] / k, 2) / 2 // lot * lot)
        if shares == 0:
            return close_out(s, day, price, "target", k)
        value = shares * k * price
        fee = cost(value, shares, sell=True)
        cash += value - fee
        pos["units"] -= shares * k
        pos["banked"] += value - fee
        pos["halved"] = True

    def risk_now(today):  # orders are placed before today's sales are known
        last = [t for t in trades[-60:] if t["exit_day"] < today][-COLD_TRADES:]
        if rules.cold_risk and len(last) == COLD_TRADES and sum(t["pnl"] for t in last) < 0:
            return rules.cold_risk
        return rules.risk

    def equity():
        return cash + sum(q["units"] * last_close[s] for s, q in open_pos.items())

    def manage(s, day, b, entered_today=False):
        o, h, l, c, v, ma, k = b
        pos = open_pos[s]
        if v <= 0:
            return
        pos["sessions"] += 1
        if pos["exit_next_open"] and not entered_today:
            close_out(s, day, o - slip(o * k) / k, pos["exit_next_open"], k)
        elif l <= pos["stop"] * (1 + NOISE):
            fill = pos["stop"] if entered_today else min(o, pos["stop"])
            close_out(s, day, fill - slip(fill * k) / k, "breakeven stop" if pos["raised"] else "stop", k)
        elif rules.exit == "target" and not entered_today and h >= pos["target"] * (1 - NOISE) and not pos["halved"]:
            (sell_half(s, day, max(o, pos["target"]), k) if rules.half_at_target
             else close_out(s, day, max(o, pos["target"]), "target", k))
        # Decisions at the close, acted on from the next session.
        if s not in open_pos:
            return
        if (rules.exit == "ma50" or pos["halved"]) and c < ma:
            pos["exit_next_open"] = "below 50-day average"
        elif pos["sessions"] <= rules.fail_days and c < pos["pivot"] * (1 - NOISE):
            pos["exit_next_open"] = "failed breakout"
        if rules.breakeven and c >= pos["price"] * (1 + rules.breakeven) * (1 - NOISE) and pos["stop"] < pos["price"]:
            pos["stop"], pos["raised"] = pos["price"], True

    prev = None
    for day in days:
        eq0, cash0, held0 = equity(), cash, set(open_pos)
        if limits and prev is not None:
            pause.update(prev, eq0)
            state = book(eq0)
        for s in list(open_pos):
            b = bars[s].get(day)
            if b is not None:
                manage(s, day, b)
            elif day > last_bar[s]:  # history ends: sell at the last price
                close_out(s, day, last_close[s], "history ends", last_k[s])
        if prev is not None:
            # Orders decided at the previous close. Best score first, within cash and the exposure limit.
            hi = (statuses[prev]["exposure"][1] if rules.market_filter and statuses[prev]["status"] else 1.0)
            most = eq0 * min(hi, rules.max_invested)
            places = rules.max_held - len(held0) if rules.max_held else len(bars)
            invested = eq0 - cash if open_pos else 0.0
            if rules.overnight:
                invested = eq0 - cash0
            reserved = spent = 0.0
            for q in by_day.get(prev, []):
                if places <= 0:
                    break
                s, k0 = q["symbol"], q["k"]
                if s in open_pos or (rules.overnight and s in held0):
                    continue
                spendable = cash0 - spent if rules.overnight else cash
                shares, risk = size_position(q["entry"], q["stop"], eq0, lot, hi, risk_now(day))
                need = shares * q["entry"] * 1.01 + 10
                if shares == 0 or reserved + need > spendable or invested + reserved + need > most + 11:
                    continue
                if limits:
                    if check_limits(state, limits, sector(s), shares, q["entry"], q["stop"], lot):
                        continue
                    state.open_risk += risk      # counted even if the order turns out not to fill
                    if sector(s):
                        state.sectors[sector(s)] = state.sectors.get(sector(s), 0.0) + shares * q["entry"]
                reserved += need
                places -= 1
                b = bars[s].get(day)
                if b is None or b[4] <= 0:
                    continue
                o, h, k = b[0] * k0, b[1] * k0, b[6]
                if h < q["entry"] * (1 - NOISE) or o > q["entry"] * 1.05 * (1 + NOISE):
                    continue
                price = max(o, q["entry"])
                price += slip(price)
                value = shares * price
                paid = value + cost(value, shares)
                if paid > (cash0 - spent if rules.overnight else cash):
                    continue
                cash -= paid
                spent += paid
                reserved = max(0.0, reserved - need)
                invested += value
                open_pos[s] = {"units": value / (price / k0), "price": price / k0, "paid": paid, "risk": risk,
                               "stop": q["stop"] / k0, "target": q["target"] / k0, "signal": prev, "day": day,
                               "status": q["status"], "vcp": q["vcp"], "score": q["score"], "exit_next_open": "",
                               "pivot": q["entry"] / k0, "sessions": 0, "banked": 0.0, "halved": False,
                               "raised": False}
                last_close[s], last_k[s] = b[3], b[6]
                manage(s, day, b, entered_today=True)
        for s in open_pos:
            b = bars[s].get(day)
            if b is not None:
                last_close[s], last_k[s] = b[3], b[6]
        eq = equity()
        curve.append((day, eq, 1 - cash / eq, len(open_pos)))
        prev = day
    for s in list(open_pos):  # value what is still held at the last price
        close_out(s, days[-1], last_close[s], "still open", last_k[s])
    curve[-1] = (days[-1], cash, *curve[-1][2:])
    c = pd.DataFrame(curve, columns=["day", "equity", "invested", "held"]).set_index("day")
    return {"trades": pd.DataFrame(trades), "curve": c, "stats": stats(c, pd.DataFrame(trades), capital)}


def curve_stats(eq: pd.Series, start_value: float | None = None) -> dict:
    s0 = start_value or float(eq.iloc[0])
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    full = pd.concat([pd.Series([s0]), eq])
    return {"total": float(eq.iloc[-1] / s0 - 1), "cagr": float((eq.iloc[-1] / s0) ** (1 / years) - 1) if years else 0.0,
            "max_dd": float((full / full.cummax() - 1).min())}


def stats(curve: pd.DataFrame, trades: pd.DataFrame, capital: float) -> dict:
    out = curve_stats(curve["equity"], capital) | {"trades": len(trades), "invested": float(curve["invested"].mean()),
                                                    "held": float(curve["held"].mean())}
    if len(trades):
        w, l = trades[trades["pnl"] > 0], trades[trades["pnl"] <= 0]
        out |= {"win_rate": len(w) / len(trades), "avg_win": float(w["ret"].mean()) if len(w) else 0.0,
                "avg_loss": float(l["ret"].mean()) if len(l) else 0.0, "avg_trade": float(trades["ret"].mean()),
                "profit_factor": float(w["pnl"].sum() / -l["pnl"].sum()) if l["pnl"].sum() < 0 else np.inf,
                "days_held": float((trades["exit_day"] - trades["entry_day"]).dt.days.mean())}
    return out
