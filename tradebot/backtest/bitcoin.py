"""Backtest of the live Bitcoin signal against simple average rules and just holding.

Decisions use the bar that closed at midnight UTC (8am in Malaysia) and trade in the next bar.
Every rule puts all of its Bitcoin money in or out, so the results compare timing, not position size.
"""

from __future__ import annotations

import pandas as pd

from ..data.cache import cached
from ..data.providers import _clean, drop_unfinished, in_ringgit
from ..strategy.proposals import bitcoin_signal_from

WINDOW = 731            # the live signal loads two years
LUNO_TAKER = 0.006      # Luno Malaysia, 30-day volume under RM5,000 (help centre, December 2026)
SLIPPAGE = 0.001        # assumed: spread and price movement while the order fills
COST = LUNO_TAKER + SLIPPAGE
BUY, OUT = "BUY ZONE", "AVOID / CASH"


def load() -> pd.DataFrame:
    """Daily BTC/MYR since September 2014: Yahoo's BTC-USD at each day's USD/MYR rate."""
    import yfinance as yf

    def fetch(symbol):
        return cached(f"backtest:{symbol}:max", 3600 * 12,
                      lambda: drop_unfinished(_clean(yf.Ticker(symbol).history(period="max")), symbol))

    return in_ringgit(fetch("BTC-USD"), fetch("MYR=X"))


def replay(df: pd.DataFrame, start) -> pd.DataFrame:
    """What the live signal would have said at each close, knowing only the past."""
    first = max(df.index.searchsorted(pd.Timestamp(start)), 219)
    rows = {}
    for i in range(first, len(df)):
        s = bitcoin_signal_from(df.iloc[max(0, i + 1 - WINDOW): i + 1])
        rows[df.index[i]] = {k: s[k] for k in ("signal", "entry", "stop")}
    return pd.DataFrame.from_dict(rows, orient="index")


def run(df: pd.DataFrame, buy: pd.Series, sell: pd.Series, entry: pd.Series | None = None,
        stop: pd.Series | None = None, cost: float = COST, delay: int = 0) -> dict:
    """Trade daily flags. Starts with 1.0 in cash and returns the value at each close, plus the trades.

    Without `entry`, buys at the next open. With it, buys only if the next bar reaches the entry price,
    and not if it opens more than 5% above it. The stop is set at purchase and does not move. If one bar
    touches both the entry and the stop, the stop is assumed to be hit.
    """
    lag = 1 + delay
    b, s = buy.shift(lag, fill_value=False).to_numpy(), sell.shift(lag, fill_value=False).to_numpy()
    e = entry.shift(lag).to_numpy() if entry is not None else None
    st = stop.shift(lag).to_numpy() if stop is not None else None
    cash, coins, level, curve, trades, pos = 1.0, 0.0, None, [], [], None

    def close_out(day, price, reason):
        nonlocal cash, coins, pos
        cash = coins * price * (1 - cost)
        trades.append(pos | {"exit_day": day, "exit": price, "ret": cash / pos["paid"] - 1, "reason": reason})
        coins, pos = 0.0, None

    for i, (day, o, h, l, c) in enumerate(df[["Open", "High", "Low", "Close"]].itertuples(name=None)):
        if coins and s[i]:
            close_out(day, o, "signal")
        elif coins and level is not None and l <= level:
            close_out(day, min(o, level), "stop")
        elif not coins and b[i] and not s[i] and (e is None or (h >= e[i] and o <= e[i] * 1.05)):
            price = o if e is None else max(o, e[i])
            pos = {"entry_day": day, "entry": price, "paid": cash}
            coins, cash = cash / (price * (1 + cost)), 0.0
            level = st[i] if st is not None else None
            if level is not None and l <= level:
                close_out(day, level, "stop")
        curve.append(cash + coins * c)
    if coins:  # value what is still held, without selling costs
        trades.append(pos | {"exit_day": df.index[-1], "exit": c, "ret": coins * c / pos["paid"] - 1,
                             "reason": "still open"})
    cols = ["entry_day", "entry", "paid", "exit_day", "exit", "ret", "reason"]
    return {"curve": pd.Series(curve, index=df.index), "trades": pd.DataFrame(trades, columns=cols)}


def stats(curve: pd.Series) -> dict:
    years = (curve.index[-1] - curve.index[0]).days / 365.25
    return {"growth": float(curve.iloc[-1] / curve.iloc[0]),
            "cagr": float((curve.iloc[-1] / curve.iloc[0]) ** (1 / years) - 1),
            "max_dd": float((curve / curve.cummax() - 1).min())}


def above_average(df: pd.DataFrame, n: int, start) -> pd.Series:
    return (df["Close"] > df["Close"].rolling(n).mean()).loc[start:]


def compare(df: pd.DataFrame, start="2015-05-01", cost: float = COST, delay: int = 0,
            signals: pd.DataFrame | None = None) -> dict[str, dict]:
    """{rule: run() result} for the live signal, two average rules and holding."""
    sig = replay(df, start) if signals is None else signals.loc[start:]
    d = df.loc[sig.index]
    always = pd.Series(True, index=d.index)
    a200 = above_average(df, 200, d.index[0]).loc[:d.index[-1]]
    c = df["Close"]
    cross = (c.rolling(50).mean() > c.rolling(200).mean()).loc[d.index]
    kw = {"cost": cost, "delay": delay}
    buy, out = sig["signal"] == BUY, sig["signal"] == OUT
    return {
        "Bot signal, with its buy point and stop": run(d, buy, out, sig["entry"], sig["stop"], **kw),
        "Bot signal only (in at BUY ZONE, out at AVOID)": run(d, buy, out, **kw),
        "Above the 200-day average": run(d, a200, ~a200, **kw),
        "50-day above the 200-day average": run(d, cross, ~cross, **kw),
        "Just holding": run(d, always, ~always, **kw),
    }
