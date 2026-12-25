import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from helpers import frame, uptrend
from tradebot.sentiment import report, sources
from tradebot.sentiment.classify import (FALLING, HYPE, LASTING, RED_FLAG, TEMPORARY, UNCLEAR, classify, earnings,
                                         headline_counts, price_facts)

NOW = datetime(2026, 12, 25, tzinfo=timezone.utc)
CALM = {"close": 10.0, "r5": 0.02, "r20": 0.06, "vol": 1.0, "above50": 0.05, "off_high": -0.02, "value": 5e7,
        "turnover": 0.002, "daily_vol": 0.02, "pinned": False, "worst_fall": -0.08}
GROWING = {"growth": 0.4, "loss": False, "year_fell": False}
NO_DATA = {"growth": None, "loss": None, "year_fell": None}


def item(title, days_ago):
    return {"at": (NOW - timedelta(days=days_ago)).isoformat(), "title": title, "link": "", "source": ""}


def news(*titles):
    return headline_counts([item(t, 1) for t in titles], NOW)


def test_growing_leader_is_lasting():
    r = classify("bursa", CALM, 92, 8, GROWING, news("Acme wins RM200m contract"))
    assert r["label"] == LASTING and r["risk"] == "lower"
    assert any("contract" in w for w in r["why"])


def test_lasting_needs_earnings_and_no_recent_collapse():
    assert classify("bursa", CALM, 92, 8, NO_DATA, news())["label"] == UNCLEAR
    assert classify("bursa", {**CALM, "worst_fall": -0.6}, 92, 8, GROWING, news())["label"] != LASTING


def test_cheap_spike_without_reason_is_hype():
    p = {**CALM, "close": 0.10, "r5": 0.40, "r20": 0.60, "vol": 6.0}
    r = classify("bursa", p, 90, 8, {"growth": None, "loss": True, "year_fell": True}, news())
    assert r["label"] == HYPE and r["risk"] == "high" and len(r["why"]) >= 4


def test_spike_backed_only_by_a_target_price_is_temporary():
    r = classify("us", {**CALM, "close": 50, "r5": 0.16}, 85, 7, {"growth": 0.05, "loss": False, "year_fell": False},
                 news("Broker raises price target on Acme"))
    assert r["label"] == TEMPORARY


def test_reddit_jump_counts_only_when_big_and_sudden():
    p = {**CALM, "r5": 0.30, "vol": 4}
    say = lambda now, before: classify("us", p, 85, 7, GROWING, news("Acme profit surges"), {"mentions": now, "before": before})["label"]
    assert say(400, 40) == HYPE
    assert say(20, 2) != HYPE and say(400, 390) != HYPE


def test_exchange_query_or_pinned_price_is_hype_and_a_crash_is_falling():
    assert classify("bursa", CALM, 92, 8, GROWING, news(), uma=True)["label"] == HYPE
    assert classify("bursa", {**CALM, "pinned": True, "turnover": 0.02}, 92, 8, GROWING, news())["label"] == HYPE
    assert classify("bursa", {**CALM, "r5": -0.4, "pinned": True}, 92, 8, GROWING, news())["label"] == FALLING


def test_missing_or_bad_news_is_never_lower_risk():
    r = classify("bursa", CALM, 92, 8, GROWING, None)
    assert r["risk"] == "medium" and "news was not checked" in r["risks"]
    assert classify("bursa", CALM, 92, 8, GROWING, news("Acme sued by supplier"))["risk"] == "medium"


def test_pinned_price_needs_steady_price_and_heavy_turnover():
    rng = np.random.default_rng(1)
    steady = frame(5 * (1 + rng.normal(0, 0.004, 120)))
    assert price_facts(steady, shares=5e7)["pinned"]          # 2% of the company a day
    assert not price_facts(steady, shares=5e9)["pinned"]
    assert not price_facts(steady)["pinned"]                  # unknown share count is not a flag
    assert not price_facts(frame(5 * np.exp(np.cumsum(rng.normal(0, 0.05, 120)))), shares=5e7)["pinned"]


def test_headline_heat_compares_this_week_with_the_three_before():
    h = headline_counts([item("a", d) for d in (1, 2, 3, 4, 5, 6)] + [item("b", d) for d in (10, 17, 24)], NOW)
    assert (h["week"], h["usual"], h["heat"]) == (6, 1.0, 6.0)
    assert headline_counts(None) is None


@pytest.mark.parametrize("title,red", [
    ("PJBumi gets Bursa UMA query", True), ("Acme prices $100 million stock offering", True),
    ("Acme profit falls 20%", True), ("Acme profit rises 20%", False), ("Acme offers new product", False)])
def test_red_flags(title, red):
    assert bool(RED_FLAG.search(title)) == red


def test_company_names_are_matched_as_whole_words():
    assert sources.short_name("Yew Lee Pacific Group Berhad") == "Yew Lee Pacific"
    assert sources.short_name("Central Global Berhad") == "Central Global"
    assert sources.mentions("PJBumi hits limit down", "PJBumi Berhad")
    assert not sources.mentions("Mikron opens plant", "Mikro MSC Berhad")


def test_earnings_loss():
    import pandas as pd
    q = pd.Series([1.0, -0.5], index=pd.to_datetime(["2025-09-30", "2026-09-30"]))
    assert earnings({"q_eps": q})["loss"] is True
    assert earnings({}) == NO_DATA


def test_unreachable_source_is_not_an_empty_answer(monkeypatch):
    def down(*a, **k):
        raise OSError("blocked")
    monkeypatch.setattr(sources, "_get", down)
    assert sources.reddit_mentions() is None and sources.uma_headlines() is None
    assert sources.google_news("Acme Berhad") is None and sources.alpaca_news(["MU"]) is None


def test_candidates_include_fallers_even_on_low_volume():
    crash = uptrend()
    crash.iloc[-2:, crash.columns.get_loc("Close")] *= 0.5
    crash["Volume"] = 1_000_000.0
    assert "X" in report.pick_candidates("bursa", {"X": crash}, {"X": 50}, {"X": 3})


def test_demo_report_saves_and_compares(tmp_path):
    rep = report.analyse("bursa")
    assert rep["data"].startswith("demo") and "Bursa" in report.text(rep)
    path, old = report.save(rep, tmp_path)
    assert old is None and json.loads(path.read_text())["market"] == "bursa"
    before = {**rep, "rows": []}
    assert len(report.compare(rep, before)) == sum(r["label"] != UNCLEAR for r in rep["rows"])


def test_reddit_rising_needs_a_real_jump():
    got = report.reddit_rising({"A": {"mentions": 90, "before": 30}, "B": {"mentions": 90, "before": 80},
                                "C": {"mentions": 5, "before": 0}})
    assert [m["symbol"] for m in got] == ["A"] and report.reddit_rising(None) == []


def test_takeover_talk_is_temporary_not_hype():
    p = {**CALM, "close": 0.35, "r5": 0.35, "vol": 3.5}
    r = classify("bursa", p, 81, 5, {"growth": -0.07, "loss": False, "year_fell": False}, news("Acme hits high on takeover speculation"))
    assert r["label"] == TEMPORARY and any("deal" in x for x in r["risks"])
