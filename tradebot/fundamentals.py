"""A company's numbers in plain words, from Yahoo's free statements (US earnings per share checked with the SEC).

Remarks for the reader. The screen, the score and the size don't use this module.
"""

from __future__ import annotations

import logging

import pandas as pd

from .analysis.canslim import _yoy as yoy
from .data.cache import cached

log = logging.getLogger(__name__)
DAY = 86_400


def _row(st: pd.DataFrame | None, *names: str) -> pd.Series | None:
    for n in names:
        if st is not None and n in st.index:
            r = pd.to_numeric(st.loc[n], errors="coerce").dropna()
            r.index = pd.to_datetime(r.index)
            if len(r):
                return r.sort_index().astype(float)
    return None


def _last(s: pd.Series | None) -> float | None:
    return None if s is None or not len(s) else float(s.iloc[-1])


def fetch(symbol: str) -> dict:
    """Sales, profit, balance sheet, currencies and the next results date. Missing parts are None."""
    import time

    import yfinance as yf

    def get():
        t = yf.Ticker(symbol)

        def part(name):
            try:
                x = getattr(t, name)
                return x if x is not None and len(x) else None
            except Exception as e:
                log.warning("%s of %s: %s", name, symbol, type(e).__name__)
                return None

        q, y, b = part("quarterly_income_stmt"), part("income_stmt"), part("quarterly_balance_sheet")
        info, cal = part("info") or {}, part("calendar") or {}
        if not info.get("currency") or not cal:            # Yahoo refuses some of many quick requests; ask once more
            time.sleep(2)
            t = yf.Ticker(symbol)
            info, cal = info if info.get("currency") else part("info") or {}, cal or part("calendar") or {}
        dates = [pd.Timestamp(d).date().isoformat() for d in cal.get("Earnings Date") or []]
        out = {
            "q_sales": _row(q, "Total Revenue", "Operating Revenue"),
            "q_profit": _row(q, "Net Income", "Net Income Common Stockholders"),
            "q_eps": _row(q, "Diluted EPS", "Basic EPS"),
            "q_eps_basic": _row(q, "Basic EPS"),
            "q_operating": _row(q, "Operating Income"),
            "a_sales": _row(y, "Total Revenue", "Operating Revenue"),
            "a_profit": _row(y, "Net Income", "Net Income Common Stockholders"),
            "equity": _last(_row(b, "Stockholders Equity", "Common Stock Equity")),
            "debt": _last(_row(b, "Total Debt")),
            "cash": _last(_row(b, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")),
            "currency": info.get("currency"), "accounts": info.get("financialCurrency"),
            "market_cap": info.get("marketCap"), "yield": info.get("trailingAnnualDividendYield"),
            "industry": info.get("industry"), "results": dates[0] if dates else None,
            "resultsEstimated": bool(cal.get("Is Earnings Date Estimate", True)),
        }
        if out["q_profit"] is None and out["a_profit"] is None:
            raise RuntimeError("no statements returned")   # don't keep an empty answer
        return out

    try:
        return cached(f"company2:{symbol}", DAY, get)
    except Exception as e:
        log.warning("company numbers of %s failed: %s", symbol, e)
        return {}


def money(x: float, cur: str | None) -> str:
    cur = {"MYR": "RM", "USD": "$"}.get(cur or "", f"{cur} " if cur else "")
    size, sign = abs(x), "-" if x < 0 else ""
    for unit, name in ((1e12, " trillion"), (1e9, " billion"), (1e6, " million")):
        if size >= unit:
            return f"{sign}{cur}{size / unit:,.1f}{name}"
    return f"{sign}{cur}{size:,.0f}"


def _change(s: pd.Series | None) -> str:
    g = yoy(s)
    if g is not None:
        if abs(g) < 0.005:
            return "about the same as a year earlier"
        return f"{'up' if g >= 0 else 'down'} {abs(g):.0%} from a year earlier"
    return "no comparison with a year earlier"


def _sane(sales: pd.Series | None) -> pd.Series | None:
    """Without quarters far above the others: Yahoo sometimes puts a full year's sales in one quarter."""
    if sales is None or len(sales) < 4:
        return sales
    return sales[[v <= 2.5 * sales.drop(d).median() for d, v in sales.items()]]


def _pe(f: dict, profit: pd.Series | None, price: float) -> str | None:
    """P/E from company value and four quarters of profit, kept only if earnings per share agree with it."""
    cap = f.get("market_cap")
    if not cap or profit is None or len(profit) < 4 or not f.get("currency") or f["currency"] != f.get("accounts") \
            or (profit.index[-1] - profit.index[-4]).days > 300:
        return None
    end, year = profit.index[-1], float(profit.tail(4).sum())
    when = f"the four quarters to {end:%b %Y}"
    if year <= 0:
        return f"No P/E: it lost money over {when}."
    eps = f.get("q_eps")
    eps = eps[eps.index.isin(profit.index[-4:])] if eps is not None else None
    if eps is None or len(eps) < 4 or eps.sum() <= 0 or not 1 / 1.4 < (price / float(eps.sum())) / (cap / year) < 1.4:
        return "P/E left out: the free figures for profit and earnings per share don't agree."
    return f"P/E {cap / year:.0f}, on {when}."


def _usable_eps(f: dict, price: float) -> pd.Series | None:
    """Earnings per share, to fill in for a profit figure the source doesn't have yet. None when it can't be trusted:
    diluted and basic disagree, or a share split or bonus issue lies between the figures and today."""
    eps, basic, profit = f.get("q_eps"), f.get("q_eps_basic"), f.get("q_profit")
    if eps is None or not f.get("market_cap") or not price or f.get("currency") != f.get("accounts"):
        return None
    if basic is not None:
        eps = eps[[d in basic.index and abs(v - basic[d]) <= 0.25 * abs(v) for d, v in eps.items()]]
    shares, both = f["market_cap"] / price, eps.index.intersection(profit.index if profit is not None else [])
    implied = [profit[d] / eps[d] for d in both if eps[d] and abs(eps[d]) * shares > 0.002 * f["market_cap"]]
    if not len(eps) or not implied or not all(1 / 1.4 < n / shares < 1.4 for n in implied):
        return None
    return eps


def assess(f: dict, price: float, as_of: str) -> dict:
    """{"points": [(sign, +1 or -1)], "text": [...], "quarters": [...], "results": date or None}"""
    if not f:
        return {"points": [], "text": ["The free source returned no company accounts, so this part is missing."],
                "quarters": [], "results": None}
    points, text = [], []
    cur = f.get("accounts") or f.get("currency")
    sales, profit = _sane(f.get("q_sales")), f.get("q_profit")
    operating, eps = f.get("q_operating"), _usable_eps(f, price)
    if sales is not None and profit is not None:      # speak about one quarter only: the newest that has both
        both = sales.index.intersection(profit.index if eps is None else profit.index.union(eps.index))
        if len(both):
            sales, profit = sales.loc[:both[-1]], profit.loc[:both[-1]]
            eps = None if eps is None else eps.loc[:both[-1]]
            if not len(profit):
                profit = None
        else:
            sales = eps = None
    elif profit is None:
        eps = None
    known = sales if sales is not None else profit
    end = known.index[-1] if known is not None else None
    full = profit                                    # with older quarters, for the yearly figures below
    missing = profit is not None and profit.index[-1] != end      # the newest quarter has earnings per share only
    if missing:
        profit = None
    by_share = eps is not None and len(eps) and eps.index[-1] == end and (missing or yoy(profit) is None)
    old = end is not None and (pd.Timestamp(as_of) - end).days > 200
    if end is not None:
        lead = f"Quarter to {end.day} {end:%b %Y}: "
        parts = []
        if sales is not None:
            parts.append(f"sales {money(sales.iloc[-1], cur)}, {_change(sales)}")
        if profit is not None:
            word = "profit" if profit.iloc[-1] >= 0 else "loss"
            parts.append(f"{word} {money(abs(profit.iloc[-1]), cur)}, " + (_change(profit) if word == "profit" else "a loss-making quarter"))
        if missing:
            parts.append(f"earnings per share {eps.iloc[-1]:.3g}, {_change(eps)} (the free data has no profit figure yet)")
        elif by_share and yoy(eps) is not None:
            parts.append(f"earnings per share {_change(eps)}")
        text.append(lead + "; ".join(parts) + ".")
        if old:
            text.append("These accounts are more than six months old, so they give no points.")
    g_sales, g_profit = yoy(sales), yoy(eps) if by_share else yoy(profit)
    growth, cautions = {"end": end.date().isoformat() if end is not None else None, "profit": g_profit, "sales": g_sales, "by_share": bool(by_share)}, []
    if not old and g_profit is not None and g_profit >= 0.25:
        before = operating is not None and end in operating.index and yoy(operating.loc[:end])
        if before not in (None, False) and before < 0:
            cautions.append("one-off")
        if g_profit > 1:
            cautions.append("low base")
    if not old:
        if (profit if not missing else eps) is not None and (profit if not missing else eps).iloc[-1] < 0:
            points.append(("Loss-making quarter", -1))
        elif g_profit is not None and g_profit >= 0.25:
            points.append(("Quarterly profit up 25% or more", 1))
        elif g_profit is not None and g_profit < -0.005:       # the text calls a smaller move 'about the same'
            points.append(("Quarterly profit fell", -1))
        if g_sales is not None and g_sales >= 0.20:
            points.append(("Quarterly sales up 20% or more", 1))
        elif g_sales is not None and g_sales < -0.005:
            points.append(("Quarterly sales fell", -1))
    profit = full
    if sales is not None and profit is not None and not missing:
        margin = (profit / sales.where(sales > 0)).dropna()
        if len(margin):
            before = margin[abs((margin.index - margin.index[-1]).days + 365) <= 20]
            text.append(f"Net margin {margin.iloc[-1]:.0%}" + (f", against {before.iloc[-1]:.0%} a year earlier." if len(before) else "."))
    y = f.get("a_profit")
    if y is not None and len(y) >= 2:
        text.append("Yearly profit: " + ", ".join(f"{d.year} {money(v, cur)}" for d, v in y.tail(4).items()) + ".")
    equity, debt, cash = f.get("equity"), f.get("debt"), f.get("cash")
    if equity and equity > 0:
        if profit is not None and len(profit) >= 4 and (profit.index[-1] - profit.index[-4]).days < 300:
            text.append(f"Return on equity {profit.tail(4).sum() / equity:.0%} over the four quarters to {profit.index[-1]:%b %Y}.")
        if debt is not None:
            text.append(f"Debt is {debt / equity:.1f} times equity" + (f", with {money(cash, cur)} in cash." if cash else "."))
            if debt / equity > 1.5:
                points.append(("Debt above 1.5 times equity", -1))
    elif equity is not None:
        text.append("Equity is negative: the company owes more than it owns.")
        points.append(("Negative equity", -1))
    if pe := _pe(f, profit, price):
        text.append(pe)
    if f.get("market_cap"):
        text.append(f"Company value {money(f['market_cap'], f.get('currency'))}" + (f", dividend yield {f['yield']:.1%}." if f.get("yield") else "."))
    due = f.get("results")
    if due and due >= as_of:
        d = pd.Timestamp(due)
        text.append(f"Next results: around {d.day} {d:%b %Y}" + (", an estimate." if f.get("resultsEstimated") else "."))
        if (d - pd.Timestamp(as_of)).days <= 30:
            text.append("That is within about 20 sessions. Results can move the price far outside the range shown.")
    else:
        due = None
    quarters = []
    if known is not None:
        for d in known.index.union(profit.index if profit is not None else known.index)[-6:]:
            quarters.append({"end": d.date().isoformat(), "sales": None if sales is None or d not in sales.index else float(sales[d]),
                             "profit": None if profit is None or d not in profit.index else float(profit[d])})
    return {"points": points, "text": text, "quarters": quarters, "results": due, "currency": cur, "growth": growth, "cautions": cautions}
