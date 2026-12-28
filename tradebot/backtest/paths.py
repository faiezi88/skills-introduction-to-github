"""What prices did after past days like today: the evidence behind the forecasts.

For every past day a stock passed the screen, take its next 20 closes as moves from that day's close, divided by the
stock's own daily volatility. A sample of these paths is kept in data/paths.npz. `forecast.py` scales them back to
one stock's price and volatility and counts how often something happened.

  python -m tradebot forecast --rebuild      # about 10 minutes, needs Alpaca for the US prices
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..config import DATA_DIR, MARKETS
from .signals import rs_table, stock_features

log = logging.getLogger(__name__)
FILE = DATA_DIR / "paths.npz"
STEPS = 20
VOL_DAYS = 60
SAMPLE = 4000
SCALE = 1000  # stored as whole thousandths
SINCE = "2015-01-01"
FIRST = {"bursa": "2016-01-04", "us": "2017-01-03"}
INDICES = {"^KLSE": SINCE, "^GSPC": SINCE, "^IXIC": SINCE, "BTC-USD": SINCE}


def volatility(close: pd.Series) -> pd.Series:
    """Daily volatility over the last 60 sessions."""
    return np.log(close).diff().rolling(VOL_DAYS).std()


def paths_of(close: pd.Series, steps: int = STEPS) -> pd.DataFrame:
    """day x step: how far the close had moved after 1..steps sessions, in daily volatilities."""
    lc, vol = np.log(close), volatility(close)
    out = pd.DataFrame({k: (lc.shift(-k) - lc) / vol for k in range(1, steps + 1)})
    return out[(vol > 0.002) & out.notna().all(axis=1)]


def screened(market: str) -> pd.DataFrame:
    """The paths of every stock-day that passed the Trend Template, the RS rating and the liquidity check."""
    from . import us
    from ..data.universe import load_universe
    from .data import load, split_at_errors

    spec = MARKETS[market]
    index = load([spec.index_symbol], SINCE)[spec.index_symbol]
    members = None
    if market == "us":
        history = us.load_history()
        hist, members = us.load(history), us.member_table(history, index.index)
    else:
        hist = split_at_errors(load(list(load_universe("bursa")["symbol"]), SINCE))
    hist = {s: d for s, d in hist.items() if len(d) >= 230}
    feats = {s: stock_features(d) for s, d in hist.items()}
    rs = rs_table(feats, members)
    rows = []
    for s, d in hist.items():
        f = feats[s]
        ok = (f["tt7"] & (f["raw"] >= spec.min_price) & (f["value"] >= spec.min_avg_value)
              & (rs[s].reindex(d.index) >= 70) & (d.index >= FIRST[market]))
        p = paths_of(d["Close"])
        ends = pd.Series(d.index, index=d.index).shift(-STEPS)
        ok &= (ends - ends.index).dt.days <= 45   # a long suspension is not a normal 20 sessions
        p = p[ok.reindex(p.index)]
        if len(p):
            p.insert(0, "symbol", s)
            rows.append(p)
    return pd.concat(rows)


def index_paths(symbol: str, since: str) -> pd.DataFrame:
    from .data import load

    return paths_of(load([symbol], since)[symbol]["Close"])


def rebuild() -> dict[str, pd.DataFrame]:
    """Write data/paths.npz and return the full tables it was sampled from."""
    full = {m: screened(m) for m in FIRST} | {s: index_paths(s, d) for s, d in INDICES.items()}
    out = {}
    for name, p in full.items():
        z = p.drop(columns="symbol", errors="ignore")
        if len(z) > SAMPLE:
            z = z.iloc[np.sort(np.random.default_rng(0).choice(len(z), SAMPLE, replace=False))]
        out[name] = np.clip(np.round(z.to_numpy() * SCALE), -32000, 32000).astype(np.int16)
        out[f"{name}:total"] = np.array([len(p), p.index.min().year, p.index.max().year])
        out[f"{name}:rose"] = (p.drop(columns="symbol", errors="ignore") > 0).mean().to_numpy()   # all cases, not the sample
    np.savez_compressed(FILE, **out)
    return full
