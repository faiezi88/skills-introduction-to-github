import json

import pandas as pd
import pytest

from helpers import frame
from tradebot import intraday
from tradebot.daily import COLLECTIONS

TODAY = pd.Timestamp("2026-12-28")
NOW = pd.Timestamp("2026-12-28 16:00", tz="UTC")


@pytest.fixture(autouse=True)
def _not_demo(monkeypatch):
    monkeypatch.setattr(intraday.SETTINGS, "demo", False)


def _state(**kw):
    return {c: {i: {"data": d, "version": 1} for i, d in kw.get(c, {}).items()} for c in COLLECTIONS}


def _buy(symbol="AAPL", stop=93, mode="manual"):
    return {"symbol": symbol, "side": "buy", "qty": 1, "price": 100, "stop": stop, "mode": mode, "at": "2026-01-01"}


def _latest(status="Confirmed Uptrend", as_of="2026-12-24", proposals=()):
    return {"overview": {"markets": {"us": {"status": status}}}, "us": {"asOf": as_of, "proposals": list(proposals)}}


WATCH = {"symbol": "AAPL", "action": "watch", "entry": 100, "at": "2026-01-01"}
SETUP = {"symbol": "OKTA", "name": "Okta", "action": "BUY SETUP", "entry": 10.1, "close": 10.0}
LOUD = [1e6] * 299 + [2e6]


def _find(state, last=None, btc=None, reported=(), frames=None):
    frames = {"AAPL": frame([100.0] * 299 + [last])} if last else frames or {}
    return intraday.find("us", state, frames, btc, TODAY, set(reported))


def test_stop_is_reported_once_and_not_after_the_daily_run_said_it():
    s = _state(trades={"t": _buy()})
    e = _find(s, 92)
    assert len(e) == 1 and "now 92.00" in e[0]["text"]
    assert _find(s, 92, reported=[e[0]["key"]]) == [] and _find(s, 96) == []
    s["stocks"]["AAPL"] = {"data": {"name": "Apple", "alerted": ["stop:manual:93"]}}
    assert _find(s, 92) == []


def test_buy_point_waits_in_a_correction_and_ignores_skips():
    s = _state(decisions={"d": WATCH}, latest=_latest("Correction"))
    assert "say wait" in _find(s, 101)[0]["text"] and _find(s, 97) == []
    assert "not to chase" in _find(s, 110)[0]["text"]
    assert _find(_state(decisions={"d": {**WATCH, "action": "skip"}}), 101) == []


def test_near_levels_alert_once_a_day_and_not_after_the_daily_run_said_it():
    s = _state(trades={"t": {**_buy(), "target": 120}})
    for price, kind in ((94, "near-stop"), (118, "near-target"), (121, "target")):
        e = _find(s, price)
        assert [x["kind"] for x in e] == [kind] and "now " in e[0]["text"]
        assert _find(s, price, reported=[e[0]["key"]]) == []
    assert _find(s, 94, reported=["AAPL|stop:manual:93"]) == []
    s["stocks"]["AAPL"] = {"data": {"name": "Apple", "alerted": ["near-stop:manual:93"]}}
    assert _find(s, 94) == []
    assert _find(_state(decisions={"d": WATCH}), 99)[0]["kind"] == "near-buy"


def test_bitcoin_uses_its_own_price():
    s = _state(trades={"t": _buy("BTC/MYR", stop=200000)})
    assert "Bitcoin" not in str(_find(s)) and _find(s) == []
    assert _find(s, btc=199000)[0]["kind"] == "stop"


def test_setups_need_volume_an_uptrend_and_fresh_levels():
    loud, quiet = {"OKTA": frame([10.0] * 299 + [10.2], LOUD)}, {"OKTA": frame([10.0] * 299 + [10.2])}
    ok = _state(latest=_latest(proposals=[SETUP]))
    assert [e["key"] for e in _find(ok, frames=loud)] == ["OKTA|setup"]
    assert _find(ok, frames=quiet) == [] and _find(ok, frames=loud, reported=["OKTA|setup"]) == []
    assert _find(_state(latest=_latest("Correction", proposals=[SETUP])), frames=loud) == []
    assert _find(_state(latest=_latest(as_of="2026-12-01", proposals=[SETUP])), frames=loud) == []


def test_run_remembers_only_what_was_sent(tmp_path, monkeypatch):
    s, sent, calls = _state(trades={"t": _buy()}), tmp_path / "sent.json", []
    monkeypatch.setattr(intraday, "todays_bars", lambda w, d: ({"AAPL": frame([100.0] * 299 + [92.0])}, {}, True))

    def fail(*a):
        raise intraday.AlertNotSent("down")

    monkeypatch.setattr(intraday, "send", fail)
    with pytest.raises(intraday.AlertNotSent, match="STOP"):
        intraday.run("us", s, sent, tmp_path / "chat", NOW)
    assert not sent.exists()                                   # so the next check tries again
    assert "dry run" in intraday.run("us", s, sent, None, NOW) and not sent.exists()

    monkeypatch.setattr(intraday, "send", lambda *a: calls.append(a))
    assert "Sent 1" in intraday.run("us", s, sent, tmp_path / "chat", NOW)
    assert "nothing was sent" in intraday.run("us", s, sent, tmp_path / "chat", NOW) and len(calls) == 1
    assert json.loads(sent.read_text())["us"]["date"] == "2026-12-28"
    intraday.run("us", s, sent, tmp_path / "chat", NOW + pd.Timedelta(days=1))
    assert len(calls) == 2                                     # a new day


def test_a_heads_up_is_not_repeated_the_next_days(tmp_path, monkeypatch):
    s, sent, calls = _state(trades={"t": _buy()}), tmp_path / "sent.json", []
    monkeypatch.setattr(intraday, "todays_bars", lambda w, d: ({"AAPL": frame([100.0] * 299 + [94.0])}, {}, True))
    monkeypatch.setattr(intraday, "send", lambda *a: calls.append(a))
    for days in (0, 1, 4):
        intraday.run("us", s, sent, tmp_path / "chat", NOW + pd.Timedelta(days=days))
    assert len(calls) == 1 and calls[0][0] == "Near your stop"
    monkeypatch.setattr(intraday, "todays_bars", lambda w, d: ({"AAPL": frame([100.0] * 299 + [92.0])}, {}, True))
    intraday.run("us", s, sent, tmp_path / "chat", NOW + pd.Timedelta(days=4))
    assert calls[-1][0] == "Stop reached"                      # the stop itself is never held back


def test_many_alerts_go_out_in_parts_and_a_failed_part_is_tried_again(tmp_path, monkeypatch):
    names = [f"S{i:02d}" for i in range(40)]
    s = _state(trades={n: {**_buy(n)} for n in names}, decisions={"d": WATCH})
    bars = {n: frame([100.0] * 299 + [94.0]) for n in names} | {"AAPL": frame([100.0] * 299 + [101.0])}
    monkeypatch.setattr(intraday, "todays_bars", lambda w, d: (bars, {}, True))
    sent, texts = tmp_path / "sent.json", []

    def second_fails(title, text, chat):
        if len(texts) == 1:
            raise intraday.AlertNotSent("down")
        texts.append(text)

    monkeypatch.setattr(intraday, "send", second_fails)
    with pytest.raises(intraday.AlertNotSent, match="BUY POINT"):
        intraday.run("us", s, sent, tmp_path / "chat", NOW)
    monkeypatch.setattr(intraday, "send", lambda title, text, chat: texts.append(text))
    intraday.run("us", s, sent, tmp_path / "chat", NOW)
    every = "\n".join(texts)
    assert all(every.count(f"NEAR STOP {n}:") == 1 for n in names) and every.count("BUY POINT AAPL") == 1
    assert all(len(t) <= intraday.MAX_PAGE for t in texts)


def test_no_prices_today_is_said_plainly(tmp_path, monkeypatch):
    monkeypatch.setattr(intraday, "todays_bars", lambda w, d: ({}, {}, False))
    r = intraday.run("us", _state(trades={"t": _buy()}), tmp_path / "s", None, NOW)
    assert "0 of 1" in r and "price source failed" in r


def test_a_buy_point_far_above_the_50_day_average_says_do_not_chase():
    text = _find(_state(decisions={"d": WATCH}), frames={"AAPL": frame([70.0] * 299 + [101])})[0]["text"]
    assert "above its 50-day average, so the rule is not to chase" in text
