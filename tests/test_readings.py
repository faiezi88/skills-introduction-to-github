import numpy as np
import pandas as pd
import pytest

from helpers import frame
from tradebot import readings


def _hist(gains, n=60):
    """Each stock moves by its gain over the 20 sessions after day 10, bought at the next open."""
    out = {}
    for s, g in gains.items():
        c = np.full(n, 10.0)
        c[30:] = 10 * (1 + g)
        out[s] = frame(c)
    return out


def _day(hist, i, marks):
    d = next(iter(hist.values())).index[i].date().isoformat()
    return {"date": d, "market": "bursa", "readings": {s: marks.get(s, {}) for s in hist}}


def test_a_signal_is_scored_against_the_other_listed_stocks():
    h = _hist({"A": 0.10, "B": 0.0, "C": 0.02})
    t = readings.score([_day(h, 10, {"A": {"pattern": "Flat base", "stage": "confirmed", "new": True}})], h)
    row = t.set_index("signal").loc["Flat base, confirmed breakout"]
    assert row["n"] == 1 and row["gain"] == pytest.approx(0.10 - 0.01)


def test_only_the_first_day_of_a_breakout_counts():
    h = _hist({"A": 0.10, "B": 0.0})
    t = readings.score([_day(h, 10, {"A": {"pattern": "Flat base", "stage": "confirmed"}})], h)
    assert t.empty


def test_days_without_twenty_later_sessions_wait():
    h = _hist({"A": 0.10, "B": 0.0})
    assert readings.score([_day(h, 50, {"A": {"pattern": "VCP", "stage": "confirmed", "new": True}})], h).empty


def test_candles_and_total_are_scored():
    h = _hist({"A": 0.10, "B": 0.0})
    marks = {"A": {"pattern": "VCP", "stage": "confirmed", "new": True, "candles": ["Hammer"]}}
    names = set(readings.score([_day(h, 10, marks)], h)["signal"])
    assert names == {"VCP, confirmed breakout", "Any confirmed breakout", "Hammer"}


def test_verdict_needs_two_hundred_cases_and_a_clear_gain():
    v = readings.verdict
    assert v(n=50, gain=0.05, margin=0.01).startswith("too early")
    assert v(n=250, gain=0.01, margin=0.02) == "no clear difference"
    assert v(n=250, gain=0.03, margin=0.02) == "better"
    assert v(n=250, gain=-0.03, margin=0.02) == "worse"


def test_report_without_finished_days():
    assert "No reading is 20 sessions old yet" in readings.report([], {})
