"""The look-alike watchlist: the two signs, the order and what is left out."""
import numpy as np
import pandas as pd

from tradebot.winners import facts, lookalikes, place, rank


def frame(path, volume=5e6, end="2026-12-28"):
    c = np.asarray(path, float)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * .99, "Close": c, "Volume": volume},
                        index=pd.bdate_range(end=end, periods=len(c)))


def market(n=40):
    """n stocks: the later ones rise more. Nine in ten peaked 60 sessions ago."""
    out = {}
    for i in range(n):
        up = np.linspace(1, 1 + i / 20, 300)
        if i % 10 != 8:
            up[-60:] = np.linspace(up[-61], up[-61] * .8, 60)
        out[f"{i:04d}.KL"] = frame(up)
    return out


def test_facts_measure_the_last_year_only():
    f = facts(frame(np.r_[np.full(60, 9.0), np.linspace(1, 2, 251), 1.9]))
    assert f["near_high"] == 1.9 / 2 and f["since_high"] == 1
    assert facts(frame(np.linspace(1, 2, 252))) is None


def test_the_latest_of_equal_highs_counts():
    assert facts(frame(np.full(300, 2.0)))["since_high"] == 0


def test_rank_puts_strong_stocks_at_a_new_high_first():
    t = rank(market(), "bursa")
    assert t.index[0] == "0038.KL" and t["signs"].iloc[0] == 2
    assert all(int(s[:4]) % 10 == 8 for s in t.index[t["signs"] == 2])
    assert t["signs"].is_monotonic_decreasing


def test_thin_cheap_and_late_stocks_are_left_out():
    m = market(20)
    m["thin.KL"] = frame(np.linspace(1, 9, 300), volume=1000)
    m["cheap.KL"] = frame(np.linspace(.05, .2, 300), volume=1e9)
    m["late.KL"] = frame(np.linspace(1, 9, 300), end="2026-12-24")
    assert set(rank(m, "bursa", "2026-12-28").index) == {s for s in m if s[0] == "0"}


def test_document_lists_the_first_tenth_and_marks_new_ones():
    d = lookalikes(market(), "bursa", {"0038.KL": "Top"}, {"0038.KL": "yes"}, lambda s: "Energy", "2026-12-28",
                   before={"stocks": [{"symbol": "0028.KL"}]})
    assert d["traded"] == 40 and d["tenth"] == 4 and len(d["stocks"]) == 4
    first = d["stocks"][0]
    assert first["name"] == "Top" and first["shariah"] == "yes" and first["isNew"] and len(first["chart"]) == 120
    assert not next(s for s in d["stocks"] if s["symbol"] == "0028.KL")["isNew"]


def test_first_run_marks_nothing_new_and_no_stocks_is_fine():
    assert not any(s["isNew"] for s in lookalikes(market(), "bursa", {}, {}, lambda s: None, "2026-12-28")["stocks"])
    assert lookalikes({}, "us", {}, {}, lambda s: None, "2026-12-28")["stocks"] == []


def test_places_follow_the_study():
    base = {"near_high": .95, "r6": .1, "range50": .1, "above200": True}
    assert place(base) == "Quiet base near the high"
    assert place({**base, "r6": .6}) == "Strong run"
    assert place({**base, "near_high": .4, "r6": .6}) == "Deep fall"
    assert place({**base, "range50": .3}) == "Uptrend near the high, swinging widely"
    assert place({**base, "near_high": .7}) == "Pullback inside an uptrend"
    assert place({**base, "near_high": .7, "above200": False}) == "Downtrend"


def test_us_uses_the_distance_from_the_low():
    m = market(20)
    for s in m:
        m[s] = m[s].assign(Close=m[s]["Close"] * 20)
    m["fell.US"] = frame(np.r_[np.full(40, 20.0), np.linspace(20, 400, 200), np.linspace(390, 300, 60)])
    t = rank(m, "us")
    assert t.index[0] == "fell.US" and t["met"].iloc[0] == ["above_low"]
