"""Pre-trade safety checks. Every order goes through check_order() before it is recorded."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import MARKETS, SETTINGS
from .fees import order_fee


@dataclass
class RiskResult:
    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def market_of(symbol: str) -> str:
    if "/" in symbol or symbol.upper().startswith("BTC"):
        return "crypto"
    if symbol.upper().endswith(".KL"):
        return "bursa"
    return "us"


def check_order(symbol: str, side: str, qty: float, price: float, cash: float, held: float,
                stop: float | None = None) -> RiskResult:
    m = MARKETS[market_of(symbol)]
    r = RiskResult(ok=True)
    side = side.lower()
    if side not in ("buy", "sell"):
        r.errors.append("side must be buy or sell")
    if not (qty > 0 and price > 0):  # also catches a missing (NaN) quantity or price
        return RiskResult(ok=False, errors=[*r.errors, "quantity and price must be positive"])
    if m.key == "bursa" and qty % m.lot_size:
        if side == "sell":      # e.g. left by a bonus issue
            r.warnings.append(f"part of this is less than a lot of {m.lot_size}: it sells on the odd lot market, often at a lower price")
        else:
            r.errors.append(f"Bursa trades in board lots of {m.lot_size} shares")
    value = qty * price
    capital = SETTINGS.capital.get(m.currency, 0)
    if side == "buy":
        if value + order_fee(m.key, value, qty) > cash + 1e-9:
            r.errors.append(f"not enough {m.currency} cash ({cash:,.2f} available, need {value + order_fee(m.key, value, qty):,.2f} with fees)")
        if capital and value > capital * SETTINGS.max_position_pct * 1.0001:
            r.warnings.append(f"position is {value / capital:.0%} of capital (limit {SETTINGS.max_position_pct:.0%})")
        if stop is None:
            r.warnings.append("no stop-loss set - Minervini/O'Neil: always define your exit before entry")
        elif stop >= price:
            r.errors.append("stop must be below the buy price")
        elif 1 - stop / price > SETTINGS.max_stop_pct + 1e-9:
            r.warnings.append(f"stop is {1 - stop / price:.1%} away (max {SETTINGS.max_stop_pct:.0%})")
    else:
        if qty > held + 1e-9:
            r.errors.append(f"cannot sell {qty} - you hold {held} (no short selling)")
    r.ok = not r.errors
    return r
