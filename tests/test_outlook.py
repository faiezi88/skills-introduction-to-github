from datetime import datetime

import pytest

from tradebot import daily, links, outlook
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
    assert "Bitcoin RM202,000 now: Correction" in t
    assert "No stock passes the screen." in t
    assert "Next session: Tue 29 Dec" in t
    assert "Fri 1 Jan: Bursa Malaysia should be closed (New Year's Day)" in t
    assert "Fri 1 Jan: US Stocks should be closed (New Year's Day)" in t
    assert "delayed" in t and "you decide" in t and "2016-2026 test" in t


def test_buy_setups_and_new_stocks_come_first_with_a_link_each():
    rows = [_proposal("5102.KL", "WATCH (market correction)"), _proposal("1155.KL", "WATCH", new=True), _proposal("3689.KL")]
    t = _text(_docs(proposals=rows))
    assert t.index("3689.KL") < t.index("1155.KL") < t.index("5102.KL")
    assert "https://www.tradingview.com/symbols/MYX-GCB/" in t and "NEW. Close" in t and "Shariah: yes" in t


def test_a_stock_line_says_wait_until_the_buy_point_is_reached():
    assert "Wait for 1.660 (2.5% higher), stop 1.580" in outlook._stock_line(_proposal())
    assert "1.2% past its buy point" in outlook._stock_line(_proposal(close=1.68))
    assert "Only watch" in outlook._stock_line(_proposal(action="WATCH (market correction)"))


def test_a_row_with_a_missing_number_is_left_out():
    t = _text(_docs(proposals=[_proposal("A", entry=None), _proposal("B")]))
    assert "(A)" not in t and "(B)" in t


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
    old = _text(_docs(**{"5102.KL": {"close": 1.65, "change": 0.02, "asOf": "2026-12-22"}}), state=state)
    assert "from Tue 22 Dec, so the stop was not checked" in old and "above your stop" not in old


def test_a_stock_at_its_stop_is_named_before_the_others():
    names = [f"S{i}" for i in range(7)]
    trades = {s: {"symbol": s, "side": "buy", "qty": 1, "price": 10, "stop": 9, "mode": "manual", "at": "2026-12-01"}
              for s in names}
    docs = _docs("us", "2026-12-28", **{s: {"close": 9.0000001 if s == "S6" else 12.0} for s in names})
    t = _text(docs, "us", _state(trades=trades), now=datetime(2026, 12, 29, 6, 40, tzinfo=MYT))
    assert "S6" in t and "at or below your stop" in t and "and 2 more" in t
    assert t.index("(S6)") < t.index("(S0)")


def test_a_holiday_gives_one_line_with_its_name():
    new_year = datetime(2027, 1, 1, 18, 0, tzinfo=MYT)
    t = _text(_docs(as_of="2026-12-31", new_session=False), now=new_year)
    assert "closed (New Year's Day)" in t and "Next session: Mon 4 Jan" in t and "\n" not in t


def test_a_repeated_run_of_the_same_day_keeps_the_whole_summary():
    assert "COMING UP" in _text(_docs(new_session=False))
    us = datetime(2026, 12, 29, 6, 40, tzinfo=MYT)     # still 28 December in New York
    assert "COMING UP" in _text(_docs("us", new_session=False), "us", now=us)


def test_late_prices_are_not_called_a_holiday():
    t = _text(_docs(as_of="2026-12-24", new_session=False))
    assert "prices of Mon 28 Dec are late" in t and "Next session: Tue 29 Dec" in t


def test_a_late_run_does_not_announce_days_that_are_over():
    t = _text(_docs(as_of="2026-12-24"))
    assert "Next session: Tue 29 Dec" in t and "25 Dec" not in t


def test_a_repeat_before_the_next_open_is_no_holiday():
    noon = datetime(2027, 1, 6, 13, 30, tzinfo=MYT)
    t = _text(_docs("us", "2027-01-05", new_session=False), "us", now=noon)
    assert "Next session: Wed 6 Jan" in t and "closed" not in t


def test_holidays_and_events_are_in_order_and_a_finished_list_is_named():
    t = _text(_docs(as_of="2027-01-14"), now=datetime(2027, 1, 14, 18, 0, tzinfo=MYT))
    assert t.index("Mon 18 Jan") < t.index("Thu 21 Jan")
    late = _text(_docs(as_of="2027-12-30"), now=datetime(2027, 12, 30, 18, 0, tzinfo=MYT))
    assert "holiday list for Bursa Malaysia has run out" in late


def test_the_nasdaq_does_not_contradict_the_market_rule():
    docs = _docs("us")
    docs["latest/overview"]["markets"]["us"]["status"] = "Confirmed Uptrend"
    docs["latest/overview"]["markets"]["us:^IXIC"] = {"status": "Correction", "close": 25187.0}
    t = _text(docs, "us", now=datetime(2026, 12, 29, 6, 40, tzinfo=MYT))
    assert "S&P 500 1,560 (+0.8%): Confirmed Uptrend, the rules allow new buys." in t
    assert "Nasdaq 25,187: Correction. That is a reason for more care." in t


def test_odds_are_shown_with_the_number_of_cases():
    call = {"market": "bursa", "horizon": 5, "p": 0.52, "low": 1520.0, "high": 1590.0, "cases": 1234}
    t = _text(_docs(), calls=[call])
    assert "KLCI in 5 sessions: 52% chance of a higher close, 8 times in 10 between 1,520 and 1,590, from 1,234 past days" in t
    assert "OUTLOOK" not in _text(_docs())


@pytest.mark.parametrize("symbol, page", [
    ("5102.KL", "MYX-GCB"), ("3689.KL", "MYX-F%26N"), ("BRK-B", "NYSE-BRK.B"), ("^KLSE", "FTSEMYX-FBMKLCI"),
    ("BTC/MYR", "BTCUSD"), ("NEWCO-A", "NEWCO.A"),
])
def test_tradingview_links(symbol, page):
    assert tradingview_url(symbol) == f"https://www.tradingview.com/symbols/{page}/"


def test_a_damaged_links_file_gives_no_links_and_no_error(tmp_path, monkeypatch):
    links._names.cache_clear()
    monkeypatch.setattr(links, "FILE", tmp_path / "bad.csv")
    (tmp_path / "bad.csv").write_bytes(b"wrong,header\n\xff\xfe,x\n")
    assert tradingview_url("5102.KL") is None and tradingview_url("OKTA").endswith("/OKTA/")
    links._names.cache_clear()


def test_an_unknown_bursa_stock_gets_no_link_instead_of_a_wrong_one():
    assert tradingview_url("9999.KL") is None
    assert tradingview_name("9999.KL", {"shortName": "Some Company Berhad"}) is None
    assert tradingview_name("OKTA", {"exchangeName": "NMS"}) == "NASDAQ:OKTA"
