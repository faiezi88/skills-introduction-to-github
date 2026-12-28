from datetime import datetime

import pytest

from tradebot import daily, outlook
from tradebot.links import tradingview_name, tradingview_url
from tradebot.sentiment.macro import MYT

NOW = datetime(2026, 12, 28, 18, 0, tzinfo=MYT)


def _state(**kw):
    return {c: {i: {"data": d, "version": 1} for i, d in kw.get(c, {}).items()} for c in daily.COLLECTIONS}


def _proposal(symbol="5102.KL", action="BUY SETUP", new=False, **kw):
    return {"symbol": symbol, "name": "Test Co", "action": action, "isNew": new, "close": 1.62, "entry": 1.66,
            "stop": 1.58, "shariah": "yes", **kw}


def _docs(market="bursa", as_of="2026-12-28", proposals=(), new_session=True, last=None, **stocks):
    chart = {"dates": ["2026-12-24", last or as_of], "close": [1500.0] * 88 + [1547.5, 1559.6]}
    m = {"status": "Correction", "close": 1559.6, "above_200": False}
    docs = {f"latest/{market}": {"asOf": as_of, "found": len(proposals), "proposals": list(proposals),
                                 "newSession": new_session},
            "latest/overview": {"markets": {market: m, "crypto": {"status": "Correction", "close": 200000.0}},
                                "charts": {market: chart, "crypto": {"dates": ["2026-12-27", "2026-12-28"],
                                                                     "close": [200000.0, 202000.0]}}}}
    return docs | {f"stocks/{s}": {"symbol": s, "name": "My Co", **d} for s, d in stocks.items()}


def _text(docs, market="bursa", state=None, **kw):
    return outlook.summary_message(docs, state or _state(), market, now=kw.pop("now", NOW), **kw)["message"]


def test_a_quiet_day_still_says_what_happened_and_what_is_coming():
    r = outlook.summary_message(_docs(), _state(), "bursa", now=NOW)
    t = r["message"]
    assert r["title"] == "Bursa Malaysia close, Mon 28 Dec"
    assert "KLCI 1,560 (+0.8%): Correction, the rules say no new buys, only watch." in t
    assert "Bitcoin RM202,000 (+1.0%)" in t
    assert "No stock passes the screen." in t
    assert "Next session: Tue 29 Dec" in t
    assert "Fri 1 Jan: Bursa Malaysia should be closed (New Year's Day)" in t
    assert "Fri 1 Jan: US Stocks should be closed (New Year's Day)" in t
    assert "delayed" in t and "you decide" in t and "2016-2026 test" in t


def test_buy_setups_and_new_stocks_come_first_with_a_link_each():
    rows = [_proposal("5102.KL", "WATCH"), _proposal("1155.KL", "WATCH", new=True), _proposal("3689.KL")]
    t = _text(_docs(proposals=rows))
    assert t.index("3689.KL") < t.index("1155.KL") < t.index("5102.KL")
    assert "https://www.tradingview.com/symbols/MYX-GCB/" in t and "NEW, watch" in t and "Shariah: yes" in t


def test_only_five_stocks_are_named():
    t = _text(_docs(proposals=[_proposal(s) for s in ("A", "B", "C", "D", "E", "F", "G")]))
    assert t.count("tradingview.com") == 5 and "7 stocks pass" in t


def test_an_index_price_from_an_older_day_is_named():
    assert "price from Thu 24 Dec" in _text(_docs(last="2026-12-24"))


def test_stocks_you_hold_show_the_distance_to_the_stop():
    buy = {"symbol": "5102.KL", "side": "buy", "qty": 1000, "price": 1.6, "stop": 1.5, "mode": "manual", "at": "2026-12-01"}
    state = _state(trades={"t": buy})
    t = _text(_docs(**{"5102.KL": {"close": 1.65, "change": 0.02}}), state=state)
    assert "YOUR STOCKS" in t and "1.650 (+2.0%), 10.0% above your stop" in t and "1000" not in t
    assert "no price today" in _text(_docs(**{"5102.KL": {}}), state=state)


def test_a_holiday_gives_one_line_with_its_name():
    new_year = datetime(2027, 1, 1, 18, 0, tzinfo=MYT)
    t = _text(_docs(as_of="2026-12-31", new_session=False), now=new_year)
    assert "closed (New Year's Day)" in t and "Next session: Mon 4 Jan" in t and "\n" not in t


def test_a_repeated_run_of_the_same_day_keeps_the_whole_summary():
    assert "COMING UP" in _text(_docs(new_session=False))
    us = datetime(2026, 12, 29, 6, 40, tzinfo=MYT)     # still 28 December in New York
    assert "COMING UP" in _text(_docs("us", new_session=False), "us", now=us)


def test_odds_are_shown_with_the_number_of_cases():
    call = {"market": "bursa", "horizon": 5, "p": 0.52, "low": 1520.0, "high": 1590.0, "cases": 1234}
    t = _text(_docs(), calls=[call])
    assert "KLCI in 5 sessions: 52% chance of a higher close, likely between 1,520 and 1,590, from 1,234 past cases" in t
    assert "OUTLOOK" not in _text(_docs())


@pytest.mark.parametrize("symbol, page", [
    ("5102.KL", "MYX-GCB"), ("3689.KL", "MYX-F%26N"), ("BRK-B", "NYSE-BRK.B"), ("^KLSE", "FTSEMYX-FBMKLCI"),
    ("BTC/MYR", "BTCUSD"), ("NEWCO-A", "NEWCO.A"),
])
def test_tradingview_links(symbol, page):
    assert tradingview_url(symbol) == f"https://www.tradingview.com/symbols/{page}/"


def test_an_unknown_bursa_stock_gets_no_link_instead_of_a_wrong_one():
    assert tradingview_url("9999.KL") is None
    assert tradingview_name("9999.KL", {"shortName": "Some Company Berhad"}) is None
    assert tradingview_name("OKTA", {"exchangeName": "NMS"}) == "NASDAQ:OKTA"
