"""Test habits of champion traders one at a time against the current rules.

The rules and the pass mark below were written on 26 December 2026, before any run on real prices.
Change neither after seeing a result: a new idea is a new test.

Pass mark. Each rule is compared with the current rules over the same RUNS random tie-breaks, after costs:
  * a higher median return a year in every period: both halves, in both Bursa and the US
  * at least MIN_GAIN more a year over the full period in both markets
  * a median worst fall no more than MAX_EXTRA_FALL deeper over the full period in both markets
A rule with no effect would beat the current rules in all four halves about 1 time in 16 by luck. With several rules
tested, one lucky pass is quite possible, so a pass is a reason to paper trade, not proof.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .engine import Rules, run

RUNS = 40
MIN_GAIN = 0.01
MAX_EXTRA_FALL = 0.02
CURRENT = "Current rules"
HABITS = {
    CURRENT: Rules(),
    "Sell a failed breakout within 10 sessions": Rules(fail_days=10),
    "Stop to breakeven after +10%": Rules(breakeven=0.10),
    "Half at +20%, rest under the 50-day average": Rules(half_at_target=True),
    "Risk 0.5% while the last 10 trades lost": Rules(cold_risk=0.005),
    "Risk 0.5% always (for comparison)": Rules(risk=0.005),
}
PERIODS = {
    "bursa": {"full": ("2016-01-01", "2026-12-24"), "first half": ("2016-01-01", "2021-06-30"),
              "second half": ("2021-07-01", "2026-12-24")},
    "us": {"full": ("2017-01-03", "2026-12-24"), "first half": ("2017-01-03", "2021-12-31"),
           "second half": ("2022-01-01", "2026-12-24")},
}


def shuffled(proposals: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Same proposals and scores, with equal scores in a random order."""
    return proposals.sample(frac=1, random_state=seed)


def _one(period: str, days: pd.DatetimeIndex, seed: int) -> list[dict]:
    market, hist, replayed, capital, habits = _SHARED
    p = replayed["proposals"]
    mixed = shuffled(p[p["day"].isin(days)], seed)
    return [{"market": market, "period": period, "run": seed, "rule": name}
            | run(market, hist, mixed, replayed["statuses"], days, capital, rules)["stats"]
            for name, rules in habits.items()]


def _share(*args) -> None:
    global _SHARED
    _SHARED = args


def compare(market: str, hist: dict, replayed: dict, capital: float, runs: int = RUNS,
            habits: dict[str, Rules] = HABITS, periods: dict | None = None, workers: int = 1) -> pd.DataFrame:
    """One row per rule, period and run. Every period starts again with the full capital and no holdings."""
    jobs = []
    for period, (a, b) in (periods or PERIODS[market]).items():
        days = replayed["days"][(replayed["days"] >= a) & (replayed["days"] <= b)]
        jobs += [(period, days, seed) for seed in range(runs)]
    shared = (market, {s: hist[s] for s in replayed["proposals"]["symbol"].unique()}, replayed, capital, habits)
    if workers > 1:
        with ProcessPoolExecutor(workers, initializer=_share, initargs=shared) as ex:
            parts = list(ex.map(_one, *zip(*jobs)))
    else:
        _share(*shared)
        parts = [_one(*j) for j in jobs]
    return pd.DataFrame([r for part in parts for r in part])


def verdicts(results: pd.DataFrame) -> pd.DataFrame:
    """Apply the pass mark. `results` holds the rows of compare() for every market."""
    m = results.groupby(["rule", "market", "period"])[["cagr", "max_dd"]].median()
    out = []
    for rule in results["rule"].unique():
        if rule == CURRENT:
            continue
        d = m.loc[rule] - m.loc[CURRENT]
        full = d.xs("full", level="period")
        halves = d.drop("full", level="period")
        out.append({"rule": rule, "better in every half": bool((halves["cagr"] > 0).all()),
                    "gain in both markets": bool((full["cagr"] >= MIN_GAIN).all()),
                    "fall no deeper": bool((full["max_dd"] >= -MAX_EXTRA_FALL).all())})
    v = pd.DataFrame(out).set_index("rule")
    v["pass"] = v.all(axis=1) & {"bursa", "us"}.issubset(set(results["market"]))
    return v
