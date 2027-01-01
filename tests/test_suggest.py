"""Buy, Watch or Skip: the reasons must match the checks, and a correction must never give a buy."""
import json

import pandas as pd
import pytest

from tradebot import forecast, fundamentals, study, suggest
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
    flat = {"growth": {"end": "2026-09-30", "profit": 0.1, "sales": 0.0}}
    assert "no strong growth" in _s(GOOD[:1], company=flat)["text"] and _s(GOOD[:1], company=flat)["code"] == "skip"
    assert _s(GOOD[:1])["code"] == "no data"
    assert _s(company={"results": "2027-01-05"})["call"] == "watch" and _s(company={"results": "2027-02-05"})["call"] == "buy"
    assert _s(close=1.10)["call"] == "watch" and _s(action="WATCH")["call"] == "watch" and _s(shares=0)["call"] == "watch"
    assert "disagree" in _s(price_check="differs 3%")["text"]
    dear = _s(market="us", close=1000.0, entry=1020.0, stop=940.0)
    assert "account size" in dear["text"] and dear["code"] == "too expensive"
    assert "unknown" in " ".join(_s()["against"])
    one_off = _s(company={"growth": {"end": "2026-06-30", "profit": 0.58, "sales": 0.1}, "cautions": ["one-off"]})
    assert one_off["call"] == "skip" and suggest.ONE_OFF in one_off["against"] and not any("profit up" in w for w in one_off["why"])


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
    assert doc["suggest"]["call"] in ("watch", "skip") 
    assert {x["suggest"] for x in calls} == {doc["suggest"]["code"]} and not any("We suggested" in k for k in forecast.groups(calls))
    json.dumps(doc, allow_nan=False)


def _accounts(**kw):
    q = pd.to_datetime(["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30", "2026-09-30"])
    return {"q_sales": pd.Series([100.0, 100, 110, 120, 130, 140], q), "q_profit": pd.Series([10.0, 10, 10, 10, 9], q[:5]),
            "q_eps": pd.Series([0.1, 0.1, 0.1, 0.1, 0.09, 0.15], q), "q_eps_basic": pd.Series([0.1, 0.1, 0.1, 0.1, 0.09, 0.15], q),
            "currency": "MYR", "accounts": "MYR", "market_cap": 1000.0} | kw


def test_the_newest_quarter_is_used_when_only_profit_is_missing():
    a = fundamentals.assess(_accounts(), 10.0, "2026-12-31")
    assert a["growth"]["end"] == "2026-09-30" and a["growth"]["profit"] == pytest.approx(0.5) and "no profit figure yet" in a["text"][0]
    assert ("Quarterly profit up 25% or more", 1) in a["points"]
    split = fundamentals.assess(_accounts(market_cap=2000.0), 10.0, "2026-12-31")       # twice the shares since: EPS can't be compared
    assert split["growth"]["end"] == "2026-06-30" and ("Quarterly profit fell", -1) in split["points"]


def test_one_off_and_low_base_profits_are_flagged():
    q = _accounts()["q_sales"].index
    f = _accounts(q_profit=pd.Series([10.0, 10, 10, 10, 9, 14], q), q_operating=pd.Series([10.0, 10, 10, 10, 9, 8], q))
    assert fundamentals.assess(f, 10.0, "2026-12-31")["cautions"] == ["one-off"]
    assert fundamentals.assess(f | {"q_profit": pd.Series([10.0, 4, 10, 10, 9, 14], q), "q_operating": None}, 10.0, "2026-12-31")["cautions"] == ["low base"]


def test_watch_is_compared_with_skip_alone():
    rows = [{"id": str(i), "made": "2027-01-04", "end": "2027-01-11", "horizon": 5, "symbol": str(i), "up": 1, "base": 0.5, "ret": r, "suggest": s}
            for i, (r, s) in enumerate([(0.0, "watch"), (0.1, "skip"), (-0.9, None), (-0.9, "no data")])]
    x = forecast.lesson("We suggested: watch", rows[:1], rows[:1] + [r for r in rows if r["suggest"] == "skip"])
    assert x["against"] == pytest.approx(-0.1)
