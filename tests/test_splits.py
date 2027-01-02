import pandas as pd
import pytest

from helpers import frame
from test_alerts import WATCH, _after, _buy, _docs, _state, _texts
from tradebot import alerts, daily, intraday
from tradebot.trading.paper import PaperAccount
from tradebot.trading.risk import check_order
from tradebot.trading.splits import adjust_decision, adjust_trade, factor, merge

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


def test_a_target_changed_after_the_split_is_left_alone():
    t = {**_buy(price=100, stop=48), "target": 65, "targetAt": "2026-06-01"}
    a = adjust_trade(t, SPLIT)
    assert (a["stop"], a["target"]) == (24, 65)
    assert adjust_trade({**t, "target": 0}, SPLIT)["target"] == 0     # 0 is a target removed in the app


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
    assert [t[:5] for t in _texts(_docs("AAPL", 48, splits=SPLIT), s)] == ["SPLIT"]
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
    assert [t[:9] for t in _texts(_docs("AAPL", 93), _state(trades=trades))] == ["NEAR LOSS"]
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


def test_a_us_buy_after_midnight_in_malaysia_belongs_to_the_session_before():
    t = {**_buy(price=100, stop=93), "at": "2026-05-31T17:30:00Z"}     # 01:30 on 1 June in Malaysia, 31 May in New York
    assert adjust_trade(t, SPLIT)["stop"] == 46.5
    assert adjust_trade({**t, "symbol": "1155.KL"}, SPLIT)["stop"] == 93
    assert adjust_trade({**t, "at": "2026-06-01T02:00:00Z", "day": "2026-06-01"}, SPLIT)["stop"] == 93   # 1 June typed in the app
    d = {**WATCH, "entry": 100, "at": t["at"]}
    assert adjust_decision(d, SPLIT)["entry"] == 50


# ---------------------------------------------------------------- the account on the computer
def account(tmp_path, ratio, qty=1000, stop=1.86, splits=None):
    close = pd.Series([2 / ratio, 2 / ratio], index=pd.to_datetime(["2026-05-29", "2026-06-02"]))   # Yahoo rescales old prices
    a = PaperAccount(tmp_path / "t.db", prices=lambda s: close,
                     splits=splits or (lambda s: [{"date": "2026-06-01", "ratio": ratio}]))
    with a._conn() as c:
        c.execute("INSERT INTO trades (ts, market, symbol, side, qty, price, fees, currency, mode, stop) VALUES "
                  "('2026-05-29T10:00:00','bursa','1155.KL','buy',?,2,0,'MYR','paper',?)", (qty, stop))
    return a


@pytest.mark.parametrize("ratio", [1.05, 1.10, 1.15, 1.25, 2.0, 0.1])
@pytest.mark.parametrize("stop", [1.86, 1.76])
def test_the_paper_account_follows_a_split(tmp_path, ratio, stop):
    a = account(tmp_path, ratio, stop=stop)
    p = a.positions().iloc[0]
    assert (p["qty"], p["avg_cost"], p["stop"]) == pytest.approx((1000 * ratio, 2 / ratio, stop / ratio))
    s = a.state("MYR")
    assert s.equity == pytest.approx(10_000) and s.paused_until is None and s.open_risk == pytest.approx(1000 * (2 - stop))
    assert any("split" in n for n in s.notes) and a.trades()["qty"].iloc[0] == 1000


def test_the_new_shares_can_be_sold(tmp_path):
    a = account(tmp_path, 1.15)
    assert not a.preview("1155.KL", "sell", 1200, 1.8)["risk"].ok
    a.place("1155.KL", "sell", 1150, 1.8, confirmed=True)
    assert a.held("1155.KL") == 0


def test_an_odd_lot_can_be_sold_but_not_bought():
    r = check_order("1155.KL", "sell", 50, 2, 0, 1050)
    assert r.ok and any("odd lot" in w for w in r.warnings)
    assert not check_order("1155.KL", "buy", 50, 2, 1000, 0, 1.9).ok


def test_part_of_a_share_is_not_counted(tmp_path):
    p = account(tmp_path, 7 / 3).positions().iloc[0]
    assert p["qty"] == 2333 and p["avg_cost"] == pytest.approx(6 / 7)


def test_a_failed_split_lookup_is_said(tmp_path):
    def down(symbol): raise OSError
    s = account(tmp_path, 1, splits=down).state("MYR")
    assert any("could not be checked" in n for n in s.notes)


# ---------------------------------------------------------------- trades written down after a split
def late(monkeypatch, price, ratio=2.0, close=5.0, logged="2026-06-20T10:00:00Z"):
    """A trade of 1 May, written down on 20 June; the split was on 1 June. Yahoo's close for 1 May is in new shares."""
    class P:
        def splits(self, symbol): return [{"date": "2026-06-01", "ratio": ratio}]
        def close_on(self, symbol, day):
            assert day == "2026-05-01"
            return close
    monkeypatch.setattr(daily, "get_provider", lambda m: P())
    t = {**_buy(price=price, stop=price * 0.93), "at": "2026-05-01T10:00:00Z", "day": "2026-05-01", "loggedAt": logged, "qty": 100}
    s = _state(trades={"t": {k: v for k, v in t.items() if v is not None}}, stocks={"AAPL": {"symbol": "AAPL"}})
    splits = daily.new_splits(s, ["AAPL"])
    s["stocks"]["AAPL"]["data"]["splits"] = splits["AAPL"]             # what the app and the next check read
    return daily.tracked(s)["AAPL"]["manual"]["stop"]


@pytest.mark.parametrize("ratio", [1.1, 1.25, 2.0, 0.1])
def test_a_late_entry_is_converted_only_if_it_is_in_old_shares(monkeypatch, ratio):
    assert late(monkeypatch, 5.1 * ratio, ratio) == pytest.approx(5.1 * 0.93)
    assert late(monkeypatch, 5.1, ratio) == pytest.approx(5.1 * 0.93)


def test_an_entry_written_down_before_the_split_needs_no_price_check(monkeypatch):
    assert late(monkeypatch, 5.6, 1.1, logged="2026-05-02T10:00:00Z") == pytest.approx(5.6 / 1.1 * 0.93)


def test_an_older_entry_without_dates_is_checked_only_for_large_splits(monkeypatch):
    assert late(monkeypatch, 5.1, 2.0, logged=None) == pytest.approx(5.1 * 0.93)
    assert late(monkeypatch, 5.1, 1.1, logged=None) == pytest.approx(5.1 / 1.1 * 0.93)


def test_the_answer_of_the_last_run_is_kept_when_the_price_fails():
    a = [{"date": "2026-06-01", "ratio": 2.0, "skip": ["t"]}]
    assert merge(a, SPLIT) == a
