import json
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from helpers import frame, uptrend
from tradebot.sentiment import macro, report, sources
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


@pytest.mark.parametrize("title", ["Why Acme earnings could be up next", "Acme profit jumps on disposal gain", "Acme targets 20pc sales growth in FY2027"])
def test_guesses_and_one_off_gains_are_not_good_news(title):
    assert news(title)["good"] == [] and news("Acme profit jumps 40%")["good"]


def test_lasting_needs_an_uptrend_that_is_not_overheated():
    label = lambda **p: classify("us", {**CALM, **p}, 92, 8, GROWING, news("Acme profit jumps"))["label"]
    assert label() == LASTING and label(r20=0.89, above50=0.49) == TEMPORARY and label(r20=0.31) == TEMPORARY and label(above50=-0.1) != LASTING


def test_a_correction_is_never_lower_risk():
    r = classify("bursa", CALM, 92, 8, GROWING, news(), correction=True)
    assert r["label"] == LASTING and r["risk"] == "medium"
    weak = classify("us", {**CALM, "above50": -0.18}, 5, 0, GROWING, news())
    assert weak["risk"] == "medium"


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
    ("Acme profit falls 20%", True), ("Acme profit rises 20%", False), ("Acme offers new product", False),
    ("Acme issues profit warning", True), ("Acme losses rise on weak demand", True), ("Acme loses contract with Petronas", True),
    ("Acme cuts full-year guidance", True), ("Acme raises guidance", False), ("Acme wins contract", False), ("Acme losses narrow", False),
    ("Acme slashes guidance", True), ("Net profit down 45%", True), ("Contract terminated by Petronas", True), ("Acme posts wider loss", True),
    ("Acme files for Chapter 11 bankruptcy", True), ("Q3 loss narrows, revenue grows 30%", False), ("Acme cuts losses as sales grow", False),
    ("Acme cuts loss forecast", False), ("Rate cut lifts market outlook", False), ("Hims weight loss revenue jumps 80%", False),
    ("Investigational therapy shows promise", False),
    ("Acme warns of lower profit", True), ("Acme posts RM20 mil loss", True), ("Auditor flags material uncertainty at Acme", True),
    ("Acme CEO arrested by MACC", True), ("MACC raids Acme office", True), ("Acme served with winding-up petition", True),
    ("Acme sees weaker earnings ahead", True), ("Acme to raise RM100m via rights issue", True),
    ("Acme posts net loss of RM5mil", True), ("Acme suffers first quarterly loss", True), ("Acme reports narrower loss", False), ("Acme posts record profit, no loss of customers", False), ("Acme charged up about new battery plant", False),
    ("Acme reports weight loss drug sales", False),
    ("Acme posts 3Q loss", True), ("Acme director charged in court with bribery", True), ("Acme warned of weaker demand", True),
    ("Court dismisses winding-up petition against Acme", False), ("MACC clears Acme", False), ("Acme narrower net loss", False),
    ("Cardiac arrest device wins approval", False), ("Weaker dollar lifts results", False), ("Human rights issue raised at summit", False)])
def test_red_flags(title, red):
    assert bool(RED_FLAG.search(title)) == red


def test_a_long_number_in_a_title_is_checked_quickly():
    start = time.perf_counter()
    assert not RED_FLAG.search("Acme posts " + "1" * 300 + " x") and not RED_FLAG.search("Acme posts " + "rm1 " * 80 + "x")
    assert time.perf_counter() - start < 1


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


def test_driver_direction_is_judged_against_its_own_normal_moves():
    rng = np.random.default_rng(3)
    calm = frame(100 * np.exp(np.cumsum(rng.normal(0, 0.002, 200))))["Close"]
    calm.iloc[-1] = calm.iloc[-21] * 1.05
    wild = frame(100 * np.exp(np.cumsum(rng.normal(0, 0.05, 200))))["Close"]
    wild.iloc[-1] = wild.iloc[-21] * 1.05
    day = calm.index[-1]
    assert macro.state(calm, day)["trend"] == "rising" and macro.state(wild, day)["trend"] == "flat"
    assert macro.state(calm.iloc[:50], day) is None
    assert macro.state(calm, day + timedelta(days=30)) is None   # old saved prices are not today's


def test_links_give_tailwinds_and_headwinds():
    now = {"Palm oil": {"trend": "rising", "r20": 0.08}, "Brent oil": {"trend": "falling", "r20": -0.1},
           "US 10-year yield": {"trend": "rising", "r20": 0.05, "before": 4.85, "last": 5.03}, "Gold": {"trend": "flat", "r20": 0.0}}
    side = lambda m, s, i: macro.effect(macro.linked(m, s, i), now)
    assert side("bursa", "5285.KL", "Packaged Foods")["tailwinds"]
    assert side("bursa", "5199.KL", "Oil & Gas E&P")["headwinds"]
    assert "4.85% to 5.03%" in side("us", "NEE", "Utilities - Regulated Electric")["headwinds"][0]
    assert not side("bursa", "7084.KL", "Farm Products")["tailwinds"]                       # eggs, not palm oil
    assert not side("us", "VST", "Utilities - Independent Power Producers")["headwinds"]
    assert side("us", "NEM", "Gold") == side("us", "KO", None) == {"tailwinds": [], "headwinds": []}


def test_overnight_note_only_after_a_big_us_chip_move():
    day = lambda x: macro.overnight({"US chip stocks": {"day": x, "asOf": "2026-12-24"}}, "2026-12-24")
    assert day(-0.01) is None and "open lower" in day(-0.05) and "open higher" in day(0.05)
    assert macro.overnight({"US chip stocks": {"day": -0.05, "asOf": "2026-12-24"}}, "2026-12-25") is None


def test_geopolitical_level_and_missing_index():
    import pandas as pd
    s = pd.Series(100.0 + np.arange(4000) % 20, index=pd.date_range("2016-01-01", periods=4000))
    day = s.index[-1]
    s.iloc[-7:] = 300
    assert macro.gpr_state(s, day)["level"] == "very high" and macro.gpr_state(s, day + timedelta(days=30)) is None
    assert macro.gpr_state(None) is None
    assert "NOT CHECKED" in macro.lines({"drivers": {}, "gpr": None, "overnight": None, "events": []})[0]


def test_one_failing_price_does_not_stop_the_report(monkeypatch):
    class Down:
        def history(self, symbol):
            raise RuntimeError("Yahoo refused")
    monkeypatch.setattr(macro, "get_provider", lambda m: Down())
    snap = macro.snapshot("2026-12-24")
    assert snap["drivers"] == {} and "NOT CHECKED: Brent oil" in macro.lines(snap)[0]


def test_metals_are_shown_even_when_calm():
    calm = {"trend": "flat", "r20": 0.03, "r60": -0.13, "off_high": -0.31}
    out = "\n".join(macro.lines({"drivers": {"Gold": calm}, "gpr": None, "overnight": None, "events": []}))
    assert "Gold +3% / -13% (-31%)" in out


def test_cybersecurity_and_metal_links():
    names = lambda m, s, i=None: [d for d, _ in macro.linked(m, s, i)]
    assert names("us", "CRWD") == names("bursa", "0249.KL") == ["Cybersecurity stocks"]
    assert names("us", "AA", "Aluminum") == ["Aluminium"] and names("us", "MSFT", "Software - Infrastructure") == []


def at(text):
    return datetime.fromisoformat(text + "+08:00")


def test_upcoming_events_are_only_the_next_days_for_that_market():
    got = lambda m: [e["event"] for e in macro.upcoming("2027-01-15", m, now=at("2027-01-15T18:00"))]
    assert got("bursa") == ["Bank Negara rate decision"] and got("us") == []


def test_us_data_tonight_is_kept_and_past_events_are_dropped():
    tonight = macro.upcoming("2027-01-13", "bursa", now=at("2027-01-13T17:50"))
    assert tonight[0]["event"].startswith("US inflation") and tonight[0]["time_myt"] == "21:30"
    later = macro.upcoming("2027-01-13", "bursa", now=at("2027-01-13T22:00"))
    assert not any(e["event"].startswith("US inflation") for e in later)


def test_missing_or_finished_calendar_is_not_an_empty_answer(monkeypatch, tmp_path):
    assert macro.upcoming("2028-02-01", "us", now=at("2028-02-02T06:40")) is None
    monkeypatch.setattr(macro, "EVENTS", tmp_path / "none.csv")
    assert macro.upcoming("2027-01-13", "us", now=at("2027-01-13T17:50")) is None
    assert "calendar NOT CHECKED" in macro.lines({"drivers": {}, "gpr": None, "overnight": None, "events": None})[-1]


@pytest.mark.parametrize("theme,title,keep", [
    ("Malaysian results", "Acme net profit jumps 40% in 3Q", True), ("Malaysian results", "Acme net profit plunges from higher base", False),
    ("Malaysian contracts", "Acme bags RM95.2mil data centre contract", True), ("US interest rates", "Shoppers fed up with prices", False),
    ("Metals", "Olympic gold medal for Malaysia", False), ("Metals", "Gold heads for weekly dip", True)])
def test_scan_headlines_must_fit_the_theme(theme, title, keep):
    import re
    words = next(t[3] for t in macro.THEMES if t[0] == theme)
    assert bool(re.search(words, title, re.I)) == keep
