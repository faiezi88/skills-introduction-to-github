"""Buy, Watch or Skip: the reasons must match the checks, and a correction must never give a buy."""
import json

import pytest

from tradebot import forecast, study, suggest
from tradebot.config import SETTINGS
from helpers import vcp_stock

GOOD = [("Relative strength of 90 or more", 1), ("Quarterly profit up 25% or more", 1)]
UP, DOWN = "Confirmed Uptrend", "Correction"


def _p(**kw):
    return {"symbol": "AAA.KL", "close": 1.0, "entry": 1.02, "stop": 0.96, "action": "BUY SETUP", "shares": 1000, "price_check": ""} | kw


def _s(points=GOOD, status=UP, company=None, market="bursa", **kw):
    return suggest.suggest(market, _p(**kw), points, company or {}, status, "2026-12-31")


def test_buy_only_in_an_uptrend():
    s = _s()
    assert s["call"] == "buy" and "1.02" in s["text"] and "0.96" in s["plan"] and "1.07" in s["plan"]
    assert _s(status=DOWN)["call"] == "watch" and "correction" in _s(status=DOWN)["text"]
    assert _s(status=None)["call"] == "watch" and "reduced size" in _s(status="Uptrend Under Pressure")["text"]


@pytest.mark.parametrize("sign", list(suggest.STOPPERS))
def test_a_warning_sign_means_skip(sign):
    s = _s(GOOD + [(sign, -1)])
    assert s["call"] == "skip" and suggest.STOPPERS[sign] in s["text"] and s["against"] and s["plan"] is None


def test_reasons_to_wait_or_skip():
    assert _s(GOOD[:1])["call"] == "skip" and "incomplete" in _s(GOOD[:1])["text"]
    q = [{"end": "2025-09-30", "profit": 10.0, "sales": 5.0}, {"end": "2026-09-30", "profit": 11.0, "sales": 5.0}]
    assert "no strong growth" in _s(GOOD[:1], company={"quarters": q})["text"]
    assert _s(company={"results": "2027-01-05"})["call"] == "watch" and _s(company={"results": "2027-02-05"})["call"] == "buy"
    assert _s(close=1.10)["call"] == "watch" and _s(action="WATCH")["call"] == "watch" and _s(shares=0)["call"] == "watch"
    assert "disagree" in _s(price_check="differs 3%")["text"]
    assert "too expensive" in _s(market="us", close=1000.0, entry=1020.0, stop=940.0)["text"]


def test_cautions_lower_the_rank_but_do_not_hide_a_stock():
    a, b, c = _p(symbol="A"), _p(symbol="B", close=1.01), _p(symbol="C")
    items = [(a, _s()), (c, _s(GOOD + [("Negative equity", -1)])), (b, _s()), (_p(symbol="D"), _s(GOOD + [("Loss-making quarter", -1)]))]
    x = suggest.advice("bursa", items, UP)
    assert x["first"] == ["B", "A", "C"] and (x["buy"], x["watch"], x["skip"]) == (3, 0, 1) and items[2][1]["first"] == 1
    assert "Buy nothing new now" in suggest.advice("bursa", [(a, _s(status=DOWN))], DOWN)["text"]


def test_bitcoin_follows_its_signal():
    assert [suggest.bitcoin(x)["call"] for x in ("AVOID / CASH", "BUY ZONE", "NEUTRAL / HOLD", "UPTREND - wait for pullback")] == ["skip", "buy", "watch", "watch"]


def test_study_saves_the_suggestion_with_the_prediction():
    df = vcp_stock()
    c = float(df["Close"].iloc[-1])
    row = _p(name="AAA", entry=round(c * 1.04, 3), stop=round(c * 0.98, 3), rs=95.0, tt_passed=8, reading={"pattern": None, "stage": None, "candles": []})
    doc, calls = study.study(df, "bursa", row, DOWN, {})
    assert doc["suggest"]["call"] in ("watch", "skip") and {x["suggest"] for x in calls} == {doc["suggest"]["call"]}
    assert f"We suggested: {doc['suggest']['call']}" in forecast.groups(calls)
    json.dumps(doc, allow_nan=False)
