"""What one order costs. The paper account and the backtests share these, so their profits are comparable."""

from __future__ import annotations

import math

from ..config import MARKETS

USDMYR = 4.2  # turns the ringgit stamp duty on US orders into dollars; the rate was mostly 3.9 to 4.8 in 2016-2026


def bursa_cost(value: float, shares: float = 0, sell: bool = False) -> float:
    """Fees for one order, from Moomoo MY's published list (a low-cost broker, checked December 2026).

    Commission 0.03% + RM3 platform fee + 0.03% clearing, all with 8% SST, then stamp duty of RM1 per RM1,000.
    """
    return (value * 0.0003 + 3 + min(value * 0.0003, 1000)) * 1.08 + min(math.ceil(value / 1000), 1000)


def us_cost(value: float, shares: float, sell: bool = False) -> float:
    """Fees for one US order at Moomoo MY (its published price list, checked December 2026).

    Commission 0.03% + USD0.99 platform fee, both with 8% SST (not charged until Moomoo MY registers for it, but
    counted here), then USD0.003 a share for settlement (at most 1%), and about 0.003% in US fees on sales.
    Malaysian stamp duty is RM1 per RM1,000 or part of it, at most RM1,000 (RM200 for ETFs, which the bot does not
    trade). Currency conversion is not included.
    """
    duty = min(math.ceil(round(value * USDMYR / 1000, 6)), 1000) / USDMYR
    return ((value * 0.0003 + 0.99) * 1.08 + min(shares * 0.003, value * 0.01) + (value * 0.00003 if sell else 0.0)
            + duty)


def order_fee(market: str, value: float, shares: float, sell: bool = False) -> float:
    if value <= 0:
        return 0.0
    if market == "bursa":
        return round(bursa_cost(value, shares, sell), 2)
    if market == "us":
        return round(us_cost(value, shares, sell), 2)
    return value * MARKETS[market].fee_pct
