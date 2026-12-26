import json

import pytest

from helpers import frame
from tradebot import alerts, daily


def _state(**kw):
    return {c: {i: {"data": d, "version": 1} for i, d in kw.get(c, {}).items()} for c in daily.COLLECTIONS}


def _docs(symbol=None, close=None, status="Confirmed Uptrend", reached=(), **stock):
    docs = {"latest/us": {"asOf": "2026-12-24", "demo": False, "reached": list(reached)},
            "latest/overview": {"markets": {"us": {"status": status}}}}
    if symbol:
        docs[f"stocks/{symbol}"] = {"symbol": symbol, "name": "Test Co", "close": close, "volRatio": 2.0, **stock}
    return docs


def _buy(price=100, stop=93, mode="manual"):
    return {"symbol": "AAPL", "side": "buy", "qty": 1, "price": price, "stop": stop, "mode": mode, "at": "2026-01-01"}


WATCH = {"symbol": "AAPL", "action": "watch", "entry": 100, "stop": 93, "at": "2026-01-01"}


def _texts(docs, state):
    return [a["text"] for a in alerts.find_alerts(docs, state, "us")["alerts"]]


def _after(docs, **kw):
    """The state the next run would read back."""
    return _state(stocks={"AAPL": docs["stocks/AAPL"]}, **kw)


def test_stop_alerts_once_and_again_only_after_recovering():
    trades = {"t": _buy()}
    day1 = _docs("AAPL", 92)
    r = alerts.find_alerts(day1, _state(trades=trades), "us")
    assert r["title"] == "Stop reached" and r["priority"] == 5 and "stop of 93.00" in r["message"]
    day2 = _docs("AAPL", 91)
    assert _texts(day2, _after(day1, trades=trades)) == []
    day3 = _docs("AAPL", 94)                                   # only 1% back above: still the same event
    assert _texts(day3, _after(day2, trades=trades)) == []
    day4 = _docs("AAPL", 92)
    assert _texts(day4, _after(day3, trades=trades)) == []
    day5 = _docs("AAPL", 99)
    assert _texts(day5, _after(day4, trades=trades)) == []
    assert len(_texts(_docs("AAPL", 92), _after(day5, trades=trades))) == 1


def test_a_changed_stop_is_a_new_level():
    day1 = _docs("AAPL", 92)
    _texts(day1, _state(trades={"t": _buy()}))
    assert len(_texts(_docs("AAPL", 88), _after(day1, trades={"t": _buy(stop=90)}))) == 1


def test_paper_and_real_stops_are_both_checked():
    t = {"a": _buy(stop=80), "b": _buy(stop=93, mode="paper")}
    texts = _texts(_docs("AAPL", 92), _state(trades=t))
    assert len(texts) == 1 and "paper trade" in texts[0]


def test_missing_price_keeps_what_was_reported():
    trades = {"t": _buy()}
    day1 = _docs("AAPL", 92)
    _texts(day1, _state(trades=trades))
    gap = _docs("AAPL", None)
    assert _texts(gap, _after(day1, trades=trades)) == []
    assert _texts(_docs("AAPL", 92), _after(gap, trades=trades)) == []


@pytest.mark.parametrize("close,status,volume,expected", [
    (101, "Confirmed Uptrend", 2.0, "Volume confirms"),
    (101, "Confirmed Uptrend", 1.0, "does not confirm"),
    (101, "Confirmed Uptrend", None, "does not confirm"),
    (101, "Correction", 2.0, "say wait"),
    (120, "Confirmed Uptrend", 2.0, "not to chase"),
])
def test_buy_point_advice(close, status, volume, expected):
    texts = _texts(_docs("AAPL", close, status, volRatio=volume), _state(decisions={"d": WATCH}))
    assert len(texts) == 1 and expected in texts[0]


def test_no_buy_alert_below_the_level_or_for_skipped_or_held_stocks():
    assert _texts(_docs("AAPL", 99), _state(decisions={"d": WATCH})) == []
    assert _texts(_docs("AAPL", 101), _state(decisions={"d": {**WATCH, "action": "skip"}})) == []
    assert _texts(_docs("AAPL", 101), _state(decisions={"d": WATCH}, trades={"t": _buy()})) == []


def test_market_change_alerts_once_and_survives_a_day_without_data():
    old = lambda m: _state(latest={"overview": {"markets": {"us": m}}})
    assert _texts(_docs(status="Correction"), old({"status": "Correction"})) == []
    assert _texts(_docs(status="Correction"), _state()) == []                    # first run ever
    gap = _docs(status=None)
    assert _texts(gap, old({"status": "Correction"})) == []
    texts = _texts(_docs(), old(gap["latest/overview"]["markets"]["us"]))
    assert texts == ["US (S&P 500): Correction -> Confirmed Uptrend."]


def test_broke_out_needs_a_cross_volume_and_no_chasing():
    loud = [1e6] * 299 + [2e6]
    f = lambda last, vol=loud: frame([10.0] * 299 + [last], vol)
    p = lambda s, **k: {"symbol": s, "name": s, "action": "BUY SETUP", "entry": 10.1, "close": 10.0, **k}
    frames = {"OK": f(10.2), "LOW": f(10.05), "FAR": f(11.0), "QUIET": f(10.2, [1e6] * 300), "WAS": f(10.2),
              "WATCH": f(10.2), "MINE": f(10.2)}
    before = [p("OK"), p("LOW"), p("FAR"), p("QUIET"), p("WAS", close=10.15), p("WATCH", action="WATCH"), p("MINE"), p("GONE")]
    assert [x["symbol"] for x in daily.broke_out(before, frames, {"MINE"})] == ["OK"]


def test_many_setups_become_one_line():
    hits = [{"symbol": f"S{i}", "name": "x", "entry": 10.0, "close": 10.2} for i in range(8)]
    texts = _texts(_docs(reached=hits), _state())
    assert len(texts) == 1 and "3 more" in texts[0]


class _Reply:
    def __init__(self, code):
        self.status_code, self.ok = code, code < 400


def test_send_keeps_the_topic_out_of_address_and_errors(tmp_path, monkeypatch):
    import requests

    topic, calls = tmp_path / "t", []
    topic.write_text("secret-topic\n")
    replies = iter([_Reply(503), _Reply(200), _Reply(403)])
    monkeypatch.setattr(requests, "post", lambda url, **k: calls.append((url, k["json"])) or next(replies))
    alerts.send("a", "b", topic, wait=0)                       # retried after the 503
    assert len(calls) == 2 and "secret" not in calls[0][0] and calls[0][1]["topic"] == "secret-topic"
    with pytest.raises(alerts.AlertNotSent) as e:
        alerts.send("a", "b", topic, wait=0)
    assert "secret" not in str(e.value) and len(calls) == 3    # a refusal is not retried


def test_quiet_and_demo_runs_send_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "send", lambda *a, **k: pytest.fail("sent"))
    f = tmp_path / "alerts.json"
    f.write_text(json.dumps({"alerts": [], "demo": False}))
    assert "nothing was sent" in alerts.send_run(tmp_path, tmp_path / "t")
    f.write_text(json.dumps({"alerts": [{"kind": "stop", "text": "x"}], "demo": True}))
    assert "never sent" in alerts.send_run(tmp_path, tmp_path / "t")
