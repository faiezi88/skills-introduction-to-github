import numpy as np
import pandas as pd


def frame(close, volume=None, spread=0.005):
    close = np.asarray(close, dtype=float)
    n = len(close)
    vol = np.full(n, 1_000_000.0) if volume is None else np.asarray(volume, dtype=float)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"Open": close, "High": close * (1 + spread), "Low": close * (1 - spread),
                         "Close": close, "Volume": vol}, index=idx)


def uptrend(n=300, start=10.0, daily=0.003):
    return frame(start * (1 + daily) ** np.arange(n))


def downtrend(n=300, start=50.0, daily=-0.003):
    return frame(start * (1 + daily) ** np.arange(n))


def vcp_stock():
    """Steady uptrend then a base with 3 contracting pullbacks (~15%, 8%, 4%) and drying volume."""
    up = list(10 * 1.004 ** np.arange(260))
    top = up[-1]
    legs = []
    for depth, rebound in ((0.15, 0.99), (0.08, 0.995), (0.04, 0.998)):
        lo = top * (1 - depth)
        legs += list(np.linspace(top, lo, 10)[1:]) + list(np.linspace(lo, top * rebound, 10)[1:])
    legs += [top * 0.996] * 6
    close = up + legs
    vol = [1_000_000] * (len(close) - 12) + [400_000] * 12
    return frame(close, vol)
