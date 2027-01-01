"""Test a limit on how many stocks are held at once.

The limits and the pass mark below were written on 27 December 2026, before any run with a limit.
Change neither after seeing a result.

The aim is a smaller worst fall, not a higher return, so the pass mark differs from the one in habits.py. Each limit is
compared with the current rules on the same runs: each run leaves out the same random SKIP of the signals for every rule
and puts equal scores in the same random order. A limit passes if, in every market:
  * the median of the paired differences in worst fall is at least MIN_CUT over the full period
  * the worst fall is smaller in at least MIN_SHARE of the runs over the full period
  * the median paired difference in worst fall is also an improvement in every other period
  * the median return a year is no more than MAX_COST lower over the full period
Holding fewer stocks also means having less money in the market, which makes any fall smaller. "At most half invested" is
there to show that effect. It has no limit on the number of stocks and is not up for adoption.
"""

from __future__ import annotations

import pandas as pd

from .engine import Rules
from .habits import CURRENT, PERIODS as RECENT, compare as _compare

RUNS = 100
SKIP = 0.10
MIN_CUT = 0.03
MIN_SHARE = 0.70
MAX_COST = 0.01
HALF = "At most half invested (for comparison)"
LIMITS = {
    CURRENT: Rules(overnight=True),
    "At most 6 stocks": Rules(overnight=True, max_held=6),
    "At most 5 stocks": Rules(overnight=True, max_held=5),
    "At most 4 stocks": Rules(overnight=True, max_held=4),
    "At most 3 stocks": Rules(overnight=True, max_held=3),
    HALF: Rules(overnight=True, max_invested=0.5),
}
PERIODS = {"bursa": RECENT["bursa"] | {"older years": ("2005-01-01", "2015-12-31")}, "us": RECENT["us"]}


def compare(market: str, hist: dict, replayed: dict, capital: float, runs: int = RUNS, workers: int = 1,
            periods: dict | None = None) -> pd.DataFrame:
    return _compare(market, hist, replayed, capital, runs, LIMITS, periods or PERIODS[market], workers, SKIP)


def paired(results: pd.DataFrame) -> pd.DataFrame:
    """Per market, period and rule: medians, and medians of the differences from the current rules in the same run."""
    key = ["market", "period", "run"]
    now = results[results["rule"] == CURRENT].set_index(key)[["cagr", "max_dd"]]
    d = results.join(now, on=key, rsuffix="_now")
    d["fall_cut"] = d["max_dd"] - d["max_dd_now"]  # falls are negative, so above zero is a smaller fall
    d["gain"] = d["cagr"] - d["cagr_now"]
    d["smaller_fall"] = d["fall_cut"] > 0
    g = d.groupby(["market", "period", "rule"], sort=False)
    out = g[["cagr", "max_dd", "win_rate", "invested", "held", "trades", "fall_cut", "gain"]].median()
    return out.assign(smaller_fall=g["smaller_fall"].mean())


def verdicts(results: pd.DataFrame) -> pd.DataFrame:
    """Apply the pass mark. `results` holds the rows of compare() for every market."""
    p, out = paired(results), []
    both = {"bursa", "us"}.issubset(set(results["market"]))
    for rule in results["rule"].unique():
        if rule in (CURRENT, HALF):
            continue
        r, now = p.xs(rule, level="rule"), p.xs(CURRENT, level="rule")
        full = r.xs("full", level="period")
        others = r.drop("full", level="period")
        cost = (now["cagr"] - r["cagr"]).xs("full", level="period")
        out.append({"rule": rule, "fall cut enough": bool((full["fall_cut"] >= MIN_CUT).all()),
                    "in most runs": bool((full["smaller_fall"] >= MIN_SHARE).all()),
                    "in every period": bool((others["fall_cut"] > 0).all()),
                    "return kept": bool((cost <= MAX_COST).all())})
    v = pd.DataFrame(out).set_index("rule")
    v["pass"] = v.all(axis=1) & both
    return v
