"""IBD-style Relative Strength rating (1-99), ranked against the whole universe.

Weighted 12-month performance, recent quarter counts double:
  score = 0.4*ROC(3m) + 0.2*ROC(6m) + 0.2*ROC(9m) + 0.2*ROC(12m)
"""

from __future__ import annotations

import pandas as pd


def rs_score(close: pd.Series) -> float | None:
    if len(close) < 130:
        return None
    c = close.iloc[-1]

    def roc(n):
        n = min(n, len(close) - 1)
        return c / close.iloc[-1 - n] - 1

    return 0.4 * roc(63) + 0.2 * roc(126) + 0.2 * roc(189) + 0.2 * roc(252)


def rs_ratings(histories: dict[str, pd.DataFrame]) -> dict[str, float]:
    scores = {s: rs_score(df["Close"]) for s, df in histories.items()}
    scores = pd.Series({k: v for k, v in scores.items() if v is not None}, dtype=float)
    if scores.empty:
        return {}
    ranks = scores.rank(pct=True)
    return {k: float(max(1, min(99, round(v * 99)))) for k, v in ranks.items()}
