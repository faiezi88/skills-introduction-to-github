"""Basic technical indicators (pure pandas, no extra dependencies)."""

from __future__ import annotations

import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, float("nan"))
    return (100 - 100 / (1 + rs)).fillna(100)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    for n in (10, 21, 50, 150, 200):
        df[f"SMA{n}"] = sma(c, n)
    df["RSI14"] = rsi(c)
    df["VOL50"] = sma(df["Volume"], 50)
    df["HIGH52"] = df["High"].rolling(252, min_periods=200).max()
    df["LOW52"] = df["Low"].rolling(252, min_periods=200).min()
    return df


def avg_daily_value(df: pd.DataFrame, n: int = 50) -> float:
    tail = df.tail(n)
    return float((tail["Close"] * tail["Volume"]).mean()) if len(tail) else 0.0
