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
    assert r["title"] == "Stop reached" and "stop of 93.00" in r["message"]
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
    assert [t[:11] for t in _texts(gap, _after(day1, trades=trades))] == ["NOT CHECKED"]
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
    assert _texts(_docs("AAPL", 97), _state(decisions={"d": WATCH})) == []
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
    def __init__(self, code, result=None, description=""):
        self.status_code, self.ok = code, code < 400
        self._body = {"ok": self.ok, "result": result, "description": description}

    def json(self):
        return self._body


@pytest.fixture
def telegram(monkeypatch):
    """Replies to hand out in order, and the calls that were made."""
    import requests

    replies, calls = [], []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:SECRET")

    def post(url, json, timeout):
        calls.append((url, json))
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    monkeypatch.setattr(requests, "post", post)
    return replies, calls


def test_send_retries_and_never_shows_the_token(tmp_path, telegram):
    import traceback

    import requests

    replies, calls = telegram
    chat = tmp_path / "chat"
    chat.write_text("42\n")
    replies += [_Reply(503), _Reply(200, {})]
    alerts.send("Title", "Body", chat, wait=0)
    assert len(calls) == 2 and calls[1][1]["chat_id"] == "42" and calls[1][1]["text"].startswith("Title\n\nBody")

    replies += [_Reply(403, description="Forbidden: bot was blocked by the user")]
    with pytest.raises(alerts.AlertNotSent, match="blocked by the user"):      # a refusal is not retried
        alerts.send("a", "b", chat, wait=0)
    replies += [requests.ConnectionError("https://api.telegram.org/bot123:SECRET/sendMessage")] * 3
    with pytest.raises(alerts.AlertNotSent) as e:
        alerts.send("a", "b", chat, wait=0)
    assert "SECRET" not in "".join(traceback.format_exception(e.value))


def test_long_messages_are_cut_at_a_line(tmp_path, telegram):
    replies, calls = telegram
    (tmp_path / "chat").write_text("42")
    replies.append(_Reply(200, {}))
    alerts.send("Title", "\n".join(["x" * 99] * 80), tmp_path / "chat")
    text = calls[0][1]["text"]
    assert len(text) <= 4096 and "More in the tracker." in text and text.endswith(alerts.TRACKER_URL)


def test_missing_token_is_said_plainly(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    (tmp_path / "chat").write_text("42")
    with pytest.raises(alerts.AlertNotSent, match="is not set"):
        alerts.send("a", "b", tmp_path / "chat")


def _wrote(chat, name, kind="private"):
    return {"message": {"chat": {"id": chat, "type": kind, "first_name": name}}}


def test_find_chat_saves_only_an_unmistakable_chat(tmp_path, telegram):
    replies, _ = telegram
    f = tmp_path / "chat"
    replies += [_Reply(200, []), _Reply(200, [_wrote(1, "A"), _wrote(2, "B")]),
                _Reply(200, [_wrote(1, "A"), _wrote(1, "A"), _wrote(9, "G", "group")])]
    for expected in ("nobody", "more than one"):
        with pytest.raises(alerts.AlertNotSent, match=expected):
            alerts.find_chat(f)
        assert not f.exists()
    assert alerts.find_chat(f) == "A" and f.read_text() == "1"


def test_every_run_sends_one_message_with_alerts_before_the_summary(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(alerts, "send", lambda title, message, chat: sent.append((title, message)))
    f, summary = tmp_path / "alerts.json", {"title": "Close", "message": "quiet day"}
    f.write_text(json.dumps({"alerts": [], "demo": False, "summary": summary}))
    assert "the summary" in alerts.send_run(tmp_path, tmp_path / "t")
    run = {"alerts": [{"kind": "stop", "text": "STOP x"}], "title": "Stop reached", "message": "STOP x", "demo": False}
    f.write_text(json.dumps({**run, "summary": summary}))
    alerts.send_run(tmp_path, tmp_path / "t")
    assert sent == [("Close", "quiet day"), ("Stop reached", "STOP x\n\nClose\nquiet day")]


def test_many_alerts_are_sent_in_parts_and_none_is_cut(tmp_path, monkeypatch):
    texts = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "x")
    monkeypatch.setattr(alerts, "_telegram", lambda method, body, *a: texts.append(body["text"]))
    (tmp_path / "t").write_text("1")
    lines = [f"STOP {i:02d} " + "x" * 200 for i in range(40)]
    (tmp_path / "alerts.json").write_text(json.dumps({"alerts": [{}] * 40, "title": "Stop reached", "demo": False,
        "message": "\n".join(lines), "summary": {"title": "Close", "message": "quiet day"}}))
    alerts.send_run(tmp_path, tmp_path / "t")
    assert all(any(x in t for t in texts) for x in lines) and texts[-1].startswith("Close")
    assert all(len(t) <= 4096 and "More in the tracker" not in t for t in texts)


def test_demo_runs_send_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(alerts, "send", lambda *a, **k: pytest.fail("sent"))
    (tmp_path / "alerts.json").write_text(json.dumps({"alerts": [{"kind": "stop", "text": "x"}], "demo": True,
                                                      "summary": {"title": "t", "message": "m"}}))
    assert "ever sent" in alerts.send_run(tmp_path, tmp_path / "t")


def test_alerts_link_to_tradingview():
    r = alerts.find_alerts(_docs("AAPL", 92), _state(trades={"t": _buy()}), "us")
    assert "https://www.tradingview.com/symbols/NASDAQ-AAPL/" in r["message"]


def test_a_price_near_the_stop_warns_once_and_then_the_stop_itself():
    trades = {"t": _buy()}
    day1 = _docs("AAPL", 94.5)
    r = alerts.find_alerts(day1, _state(trades=trades), "us")
    assert r["title"] == "Near your stop" and "1.6% above your stop of 93.00" in r["message"]
    day2 = _docs("AAPL", 96)                                    # a hovering price stays quiet
    assert _texts(day2, _after(day1, trades=trades)) == []
    day3 = _docs("AAPL", 94)
    assert _texts(day3, _after(day2, trades=trades)) == []
    day4 = _docs("AAPL", 92)
    assert [x.split()[0] for x in _texts(day4, _after(day3, trades=trades))] == ["STOP"]
    assert _texts(_docs("AAPL", 94), _after(day4, trades=trades)) == []      # back above the stop is no news


def test_near_the_loss_limit_without_a_stop_and_no_broker_order_for_paper():
    assert "NEAR LOSS LIMIT" in _texts(_docs("AAPL", 93), _state(trades={"t": _buy(stop=None)}))[0]
    paper = _texts(_docs("AAPL", 94), _state(trades={"t": _buy(mode="paper")}))[0]
    assert "paper trade" in paper and "broker" not in paper


def test_the_target_warns_when_near_and_when_reached():
    trades = {"t": {**_buy(), "target": 120}}
    day1 = _docs("AAPL", 118)
    assert "1.7% below your target of 120.00" in _texts(day1, _state(trades=trades))[0]
    day2 = _docs("AAPL", 120)
    r = alerts.find_alerts(day2, _after(day1, trades=trades), "us")
    assert r["title"] == "Target reached" and len(r["alerts"]) == 1
    day3 = _docs("AAPL", 118)
    assert _texts(day3, _after(day2, trades=trades)) == []
    assert "20% above your cost. No target is set." in _texts(_docs("AAPL", 121), _state(trades={"t": _buy()}))[0]


def test_near_the_buy_point_warns_once_and_then_the_buy_point_itself():
    d = {"d": WATCH}
    day1 = _docs("AAPL", 98.5)
    r = alerts.find_alerts(day1, _state(decisions=d), "us")
    assert r["title"] == "Near your buy point" and "1.5% below your buy point of 100.00" in r["message"]
    day2 = _docs("AAPL", 101)
    assert [x[:9] for x in _texts(day2, _after(day1, decisions=d))] == ["BUY POINT"]
    assert _texts(_docs("AAPL", 99), _after(day2, decisions=d)) == []
    assert _texts(_docs("AAPL", 99), _state(decisions={"d": {**WATCH, "action": "skip"}})) == []


def test_adding_shares_does_not_repeat_the_20_percent_alert():
    first, more = _buy(), {**_buy(price=125), "at": "2026-02-01"}
    day1 = _docs("AAPL", 121)
    assert len(_texts(day1, _state(trades={"a": first}))) == 1
    assert _texts(_docs("AAPL", 138), _after(day1, trades={"a": first, "b": more})) == []


def test_a_cheap_bursa_stock_warns_one_price_step_away():
    def texts(close):
        docs = {"latest/us": {"asOf": None}, "latest/overview": {"markets": {}},
                "stocks/X": {"symbol": "0001.KL", "name": "X", "close": close}}
        return _texts(docs, _state(trades={"t": {**_buy(price=0.215, stop=0.2), "symbol": "0001.KL"}}))

    assert texts(0.205)[0].startswith("NEAR STOP") and texts(0.21) == [] and texts(0.2)[0].startswith("STOP")


def test_a_stopped_or_losing_position_is_not_told_to_take_profit():
    both = _texts(_docs("AAPL", 105), _state(trades={"t": {**_buy(stop=105), "target": 105}}))
    assert len(both) == 1 and both[0].startswith("STOP")
    low = _texts(_docs("AAPL", 96), _state(trades={"t": {**_buy(stop=90), "target": 95}}))
    assert "not above your cost" in low[0] and "profit" not in low[0]


def test_an_old_close_gives_no_heads_up_but_keeps_what_was_reported():
    trades = {"t": _buy()}
    day1 = _docs("AAPL", 94)
    _texts(day1, _state(trades=trades))
    day2 = _docs("AAPL", 94, asOf="2026-12-22")
    assert [t[:11] for t in _texts(day2, _after(day1, trades=trades))] == ["NOT CHECKED"]
    assert _texts(_docs("AAPL", 94), _after(day2, trades=trades)) == []


def test_a_stop_reached_comes_before_every_other_alert():
    trades = {"a": {**_buy(), "symbol": "AAA", "target": 120}, "b": {**_buy(), "symbol": "BBB"}}
    docs = _docs() | {"stocks/AAA": {"symbol": "AAA", "name": "A", "close": 125}, "stocks/BBB": {"symbol": "BBB", "name": "B", "close": 90}}
    r = alerts.find_alerts(docs, _state(trades=trades), "us")
    assert r["title"] == "Stop reached" and [a["kind"] for a in r["alerts"]] == ["stop", "target"]


def test_rounding_noise_does_not_hide_a_close_exactly_at_the_level():
    def held(close):
        return _texts(_docs("AAPL", close), _state(trades={"t": _buy(price=0.42, stop=0.39)}))

    assert held(0.3900001)[0].startswith("STOP") and held(0.40) == []
    s = _state(decisions={"d": {**WATCH, "entry": 1.11}})
    assert _texts(_docs("AAPL", 1.1099999), s)[0].startswith("BUY POINT") and _texts(_docs("AAPL", 1.08), s) == []
    a = daily.assess_stock(frame([0.42] * 299 + [0.3900001]), 80, {"avg_cost": 0.42, "stop": 0.39}, None)
    assert a["headline"] == "Stop hit"


def test_no_chasing_far_above_the_50_day_average():
    docs = _docs("AAPL", 101, volRatio=2.0, ma50=80)
    assert "26% above its 50-day average, so the rule is not to chase" in _texts(docs, _state(decisions={"d": WATCH}))[0]
    run_up = frame([10.0] * 270 + [14.0] * 29 + [14.3], [1e6] * 299 + [2e6])           # about 16% above the average
    steep = frame([10.0] * 290 + [13.8] * 9 + [14.3], [1e6] * 299 + [2e6])             # about 33% above
    before = [{"symbol": s, "name": s, "action": "BUY SETUP", "entry": 14.1, "close": 14.0} for s in ("OK", "STEEP")]
    assert [x["symbol"] for x in daily.broke_out(before, {"OK": run_up, "STEEP": steep}, set())] == ["OK"]
    note = daily.assess_stock(steep, 90, None, {"action": "watch", "entry": 14.1})
    assert "Extended" in str(note) and "above its 50-day average" in str(note)
