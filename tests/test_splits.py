import pandas as pd
import pytest

from helpers import frame
from test_alerts import WATCH, _after, _buy, _docs, _state, _texts
from tradebot import alerts, daily, intraday
from tradebot.trading.splits import adjust_trade, factor, merge

SPLIT = [{"date": "2026-06-01", "ratio": 2.0}]
TODAY = pd.Timestamp("2026-12-28")


def test_factor_counts_only_later_splits():
    s = SPLIT + [{"date": "2026-09-01", "ratio": 1.5}]
    assert factor(s, "2026-01-01") == 3 and factor(s, "2026-06-01") == 1.5 and factor(s, "2026-09-01") == 1
    assert merge(SPLIT, s) == s and factor(None, "2026-01-01") == 1


def test_a_stop_changed_after_the_split_is_left_alone():
    t = {**_buy(price=100, stop=48), "target": 120, "stopAt": "2026-06-02"}
    a = adjust_trade(t, SPLIT)
    assert (a["qty"], a["price"], a["stop"], a["target"]) == (2, 50, 48, 60)
    assert t["qty"] == 1                                              # the journal entry itself is untouched


def test_a_split_is_no_false_stop_and_is_reported_once():
    trades = {"t": _buy()}
    day1 = _docs("AAPL", 50, splits=SPLIT)
    texts = _texts(day1, _state(trades=trades))
    assert len(texts) == 1 and "1 share became 2" in texts[0] and "stop 46.50" in texts[0]
    day2 = _docs("AAPL", 46, splits=SPLIT)                            # a real break of the adjusted stop
    texts = _texts(day2, _after(day1, trades=trades))
    assert len(texts) == 1 and texts[0].startswith("STOP") and "46.50" in texts[0]


def test_splits_move_buy_points_too():
    s = _state(decisions={"d": WATCH})
    assert [t[:5] for t in _texts(_docs("AAPL", 49, splits=SPLIT), s)] == ["SPLIT"]
    assert any("buy point 50.00" in t and t.startswith("BUY POINT") for t in _texts(_docs("AAPL", 51, splits=SPLIT), s))


def test_an_unlisted_split_is_suspected_after_a_crash():
    t = _state(trades={"t": _buy()})
    assert "bonus issue or split" in _texts(_docs("AAPL", 50, change=-0.5), t)[0]
    assert "The rule is to sell." in _texts(_docs("AAPL", 92, change=-0.05), t)[0]


def test_intraday_uses_splits_of_the_same_day():
    s = _state(trades={"t": _buy()}, stocks={"AAPL": {"symbol": "AAPL"}})
    f = {"AAPL": frame([50.0] * 300)}
    today = {"AAPL": [{"date": "2026-12-28", "ratio": 2.0}]}
    assert intraday.find("us", s, f, None, TODAY, set())[0]["kind"] == "stop"
    assert intraday.find("us", s, f, None, TODAY, set(), today) == []
    s["stocks"]["AAPL"]["data"]["splits"] = today["AAPL"]             # saved by an earlier daily run
    assert intraday.find("us", s, f, None, TODAY, set()) == []


def test_part_shares_left_after_a_bonus_issue_close_the_position():
    s = _state(trades={"a": {**_buy(price=10, stop=9), "qty": 100},
                       "b": {**_buy(price=5), "side": "sell", "qty": 233, "at": "2026-07-01"}})
    assert daily.tracked(s, {"AAPL": [{"date": "2026-06-01", "ratio": 7 / 3}]})["AAPL"].get("manual") is None


@pytest.mark.parametrize("mode", ["manual", "paper"])
def test_selling_everything_clears_the_old_stop(mode):
    s = _state(trades={"a": _buy(mode=mode), "b": {**_buy(mode=mode), "side": "sell", "at": "2026-02-01"},
                       "c": {**_buy(stop=None, mode=mode), "at": "2026-03-01"}})
    assert daily.tracked(s)["AAPL"][mode]["stop"] is None


def test_splits_are_kept_when_the_source_fails(monkeypatch):
    s = _state(trades={"t": _buy()}, stocks={"AAPL": {"symbol": "AAPL", "splits": SPLIT}})

    class Down:
        def splits(self, symbol): raise OSError

    class Up:
        def splits(self, symbol): return [{"date": "2020-08-31", "ratio": 4.0}, {"date": "2026-09-01", "ratio": 1.5}]

    monkeypatch.setattr(daily, "get_provider", lambda m: Down())
    assert daily.new_splits(s, ["AAPL"]) == {"AAPL": SPLIT}
    monkeypatch.setattr(daily, "get_provider", lambda m: Up())
    assert [x["date"] for x in daily.new_splits(s, ["AAPL"])["AAPL"]] == ["2026-06-01", "2026-09-01"]


def test_no_stop_alerts_at_the_largest_loss_allowed():
    trades = {"t": _buy(stop=None)}
    assert _texts(_docs("AAPL", 93), _state(trades=trades)) == []
    day1 = _docs("AAPL", 91)
    r = alerts.find_alerts(day1, _state(trades=trades), "us")
    assert r["title"] == "Loss limit passed" and "at most 8%" in r["message"]
    assert _texts(_docs("AAPL", 90), _after(day1, trades=trades)) == []
    f = {"AAPL": frame([100.0] * 299 + [70.0])}
    assert [e["kind"] for e in intraday.find("us", _state(trades=trades), f, None, TODAY, set())] == ["loss"]


def test_a_missing_or_old_price_is_said_once_for_held_stocks():
    trades = {"t": _buy()}
    for doc in (_docs("AAPL", None), _docs("AAPL", 99, asOf="2026-12-22")):
        r = alerts.find_alerts(doc, _state(trades=trades), "us")
        assert r["title"] == "Stop could not be checked" and "2026-12-24" in r["message"]
        assert _texts(_docs("AAPL", None), _after(doc, trades=trades)) == []
    assert _texts(_docs("AAPL", None), _state(decisions={"d": WATCH})) == []


def test_intraday_tells_a_holiday_from_a_failed_source(tmp_path, monkeypatch):
    monkeypatch.setattr(intraday.SETTINGS, "demo", False)
    s = _state(trades={"t": _buy()})
    now = pd.Timestamp("2026-12-28 16:00", tz="UTC")

    def check(*bars):
        monkeypatch.setattr(intraday, "todays_bars", lambda w, d: bars)
        return intraday.run("us", s, tmp_path / "s", None, now)

    assert "looks closed" in (r := check({}, {}, True)) and "NOT CHECKED" not in r
    assert "source failed" in (r := check({}, {}, False)) and "NOT CHECKED" in r
    r = check({"^GSPC": frame([100.0] * 300)}, {}, True)              # the market trades, this stock has no price
    assert "0 of 1" in r and "NOT CHECKED" in r
