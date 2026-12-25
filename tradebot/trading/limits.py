"""Portfolio risk limits: total open risk, sector size, and a pause after a set loss.

Each currency account (MYR for Bursa and Bitcoin, USD for US stocks) is measured on its own, against its own
capital setting. If both stay inside a limit, so does the whole portfolio.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from ..config import SETTINGS
from ..data.providers import get_provider
from .risk import market_of


@dataclass(frozen=True)
class Limits:
    """Shares of the account value. 0 switches a limit off."""
    open_risk: float = 0.06
    sector: float = 0.25
    drawdown: float = 0.10
    pause_days: int = 30

    @classmethod
    def from_settings(cls) -> "Limits":
        return cls(SETTINGS.max_open_risk, SETTINGS.max_sector_pct, SETTINGS.pause_drawdown, int(SETTINGS.pause_days))


class DrawdownPause:
    """Pause new buys once the account is `drawdown` below its peak.

    After `pause_days` calendar days buying resumes and the peak is measured again from the value then.
    Without that restart, an account that has sold everything could never recover and would stay paused.
    """

    def __init__(self, limits: Limits):
        self.limits, self.peak, self.until = limits, 0.0, None

    def update(self, day: pd.Timestamp, equity: float) -> bool:
        if self.until is not None and day >= self.until:
            self.until, self.peak = None, equity
        self.peak = max(self.peak, equity)
        if self.until is None and self.limits.drawdown and equity <= self.peak * (1 - self.limits.drawdown) + 1e-9:
            self.until = day + pd.Timedelta(days=self.limits.pause_days)
        return self.until is not None


@dataclass
class AccountState:
    currency: str
    equity: float
    peak: float
    open_risk: float                       # loss from cost if every stop is hit
    sectors: dict = field(default_factory=dict)
    paused_until: pd.Timestamp | None = None
    notes: list = field(default_factory=list)

    @property
    def drawdown(self) -> float:
        return self.equity / self.peak - 1 if self.peak > 0 else 0.0


def closes(symbol: str) -> pd.Series | None:
    """Daily closes in the account's currency, or None if there is no usable price."""
    market = market_of(symbol)
    try:
        df = get_provider("crypto" if market == "crypto" else "stock").history(symbol)
        if df is None or df.empty:
            return None
        c = df["Close"]
        if df.attrs.get("currency") == "USD" and market == "crypto":
            rate = get_provider("stock").history("MYR=X", period="6mo")
            if rate.empty:
                return None
            c = c * float(rate["Close"].iloc[-1])   # past days at today's rate
        return c
    except Exception:
        return None


def account_state(trades: pd.DataFrame, currency: str, capital: float,
                  prices: Callable[[str], pd.Series | None], limits: Limits,
                  sector_of: Callable[[str], str | None], today: pd.Timestamp | None = None) -> AccountState:
    """Work out the account from its trades (in time order) and daily closes."""
    today = (today or pd.Timestamp.now()).normalize()
    t = trades[trades["currency"] == currency] if len(trades) else trades
    if t.empty:
        return AccountState(currency, capital, capital, 0.0)
    trade_days = pd.to_datetime(t["ts"], format="ISO8601").dt.normalize()
    days = pd.date_range(min(trade_days.min(), today), today)
    notes, held, equity = [], {}, pd.Series(float(capital), index=days)
    for symbol, g in t.groupby("symbol", sort=False):
        qty, cost, stop = 0.0, 0.0, None
        flows, qtys, costs = {}, {}, {}
        for d, x in zip(trade_days[g.index], g.itertuples()):
            if x.side == "buy":
                qty, cost = qty + x.qty, cost + x.qty * x.price + x.fees
                stop = x.stop if pd.notna(x.stop) else stop
                flow = -x.qty * x.price - x.fees
            else:
                cost -= cost / qty * x.qty if qty else 0.0
                qty -= x.qty
                flow = x.qty * x.price - x.fees
            flows[d], qtys[d], costs[d] = flows.get(d, 0.0) + flow, qty, cost

        def daily(values):
            return pd.Series(values).reindex(days).ffill().fillna(0.0)

        q, at_cost = daily(qtys), daily(costs)
        p = prices(symbol)
        value = at_cost if p is None else (q * p.reindex(days.union(p.index)).ffill().reindex(days)).fillna(at_cost)
        equity += pd.Series(flows).reindex(days).fillna(0.0).cumsum() + value
        if qty <= 1e-9:
            continue
        if p is None:
            notes.append(f"{symbol}: no price, valued at cost")
        if stop is None:
            notes.append(f"{symbol}: no stop set, assumed to lose {SETTINGS.max_stop_pct:.0%}")
        held[symbol] = (float(value.iloc[-1]), max(0.0, cost - qty * stop) if stop is not None
                        else cost * SETTINGS.max_stop_pct)

    pause = DrawdownPause(limits)
    pause.peak = float(capital)
    paused = False
    for d, e in equity.items():
        paused = pause.update(d, float(e))
    sectors: dict[str, float] = {}
    for symbol, (value, _) in held.items():
        name = sector_of(symbol)
        if name:
            sectors[name] = sectors.get(name, 0.0) + value
        else:
            notes.append(f"{symbol}: sector unknown, not counted in the sector limit")
    return AccountState(currency, float(equity.iloc[-1]), pause.peak, sum(r for _, r in held.values()), sectors,
                        pause.until if paused else None, notes)


def check_limits(s: AccountState, limits: Limits, sector: str | None, qty: float, price: float,
                 stop: float | None, lot: float = 1) -> list[str]:
    """Reasons why buying `qty` would break a limit. Empty means it fits."""
    out = []
    if s.paused_until is not None:
        out.append(f"new buys are paused until {s.paused_until.date()}: the {s.currency} account fell "
                   f"{limits.drawdown:.0%} from its peak (now {-s.drawdown:.1%} below)")

    def fits(room: float, each: float) -> str:
        n = max(0.0, math.floor(room / each / lot + 1e-9) * lot)
        return f"largest buy that fits: {n:g}"

    each = price - stop if stop is not None else price * SETTINGS.max_stop_pct
    if limits.open_risk and each > 0:
        room = s.equity * limits.open_risk - s.open_risk
        if qty * each > room + 1e-9:
            out.append(f"total open risk would be {(s.open_risk + qty * each) / s.equity:.1%} of the {s.currency} "
                       f"account (limit {limits.open_risk:.0%}); {fits(room, each)}")
    if limits.sector and sector:
        have = s.sectors.get(sector, 0.0)
        room = s.equity * limits.sector - have
        if qty * price > room + 1e-9:
            out.append(f"{sector} would be {(have + qty * price) / s.equity:.0%} of the {s.currency} account "
                       f"(limit {limits.sector:.0%}); {fits(room, price)}")
    return out
