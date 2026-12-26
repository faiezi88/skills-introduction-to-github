"""Share splits and bonus issues after a purchase: Yahoo rescales old prices, the journal does not."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from test_daily import _buy, _state
from tradebot import alerts, daily
from tradebot.trading.paper import PaperAccount, positions_from
from tradebot.trading.risk import check_order
from tradebot.trading.splits import apply_splits, find_splits

SPLIT = pd.Series({pd.Timestamp("2026-01-07"): 2.0})
CLOSE = pd.Series([5.0, 5.1, 5.0], index=pd.to_datetime(["2026-01-02", "2026-01-06", "2026-01-07"]))   # rescaled


SAVED = {"1": {"factor": 2.0, "stopWas": 9.3, "stopFactor": 2.0, "stopAt": None, "check": False}}


def frame(**kw):
    return pd.DataFrame([{"id": "1", "ts": "2026-01-02T10:00:00", "symbol": "A", "side": "buy", "qty": 250.0,
                          "price": 10.0, "stop": 9.3, "target": 12.0, "fees": 1.0} | kw])


def adjusted(**kw):
    t = frame(**kw)
    return apply_splits(t, find_splits(t, lambda s: CLOSE, lambda s: SPLIT)).iloc[0]


def test_quantity_price_and_stop_follow_a_bonus_issue():
    t = adjusted()
    assert (t["qty"], t["price"], t["stop"], t["target"], t["fees"]) == (500, 5.0, 4.65, 6.0, 1.0)


def test_a_trade_made_after_the_split_is_left_alone():
    assert adjusted(ts="2026-01-07T10:00:00", price=5.0, qty=500.0, stop=4.65)["qty"] == 500


def test_a_trade_already_rewritten_by_hand_is_left_alone():
    assert adjusted(price=5.0, qty=500.0, stop=4.65)["qty"] == 500


def test_a_stop_already_moved_by_hand_is_left_alone():
    t = adjusted(stop=4.8)
    assert t["qty"] == 500 and t["stop"] == 4.8


def test_a_trailing_stop_changed_since_the_check_is_left_alone():
    f = find_splits(frame(), lambda s: CLOSE, lambda s: SPLIT)
    assert apply_splits(frame(stop=4.9), f).iloc[0]["stop"] == 4.9


def test_no_split_data_changes_nothing():
    assert find_splits(frame(), lambda s: CLOSE, lambda s: None) == {}
    assert find_splits(frame(stop=None), lambda s: None, lambda s: SPLIT)["1"]["factor"] == 2.0


def test_paper_account_is_not_paused_by_a_bonus_issue(tmp_path):
    a = PaperAccount(tmp_path / "t.db", prices=lambda s: CLOSE, splits=lambda s: SPLIT)
    with a._conn() as c:
        c.execute("INSERT INTO trades (ts, market, symbol, side, qty, price, fees, currency, mode, stop)"
                  " VALUES ('2026-01-02T10:00:00','bursa','1155.KL','buy',250,10,0,'MYR','paper',9.3)")
    s = a.state("MYR")
    assert s.equity == pytest.approx(10_000) and s.paused_until is None
    assert s.open_risk == pytest.approx(175) and any("split" in n for n in s.notes)


def test_daily_update_uses_split_shares_everywhere(monkeypatch):
    monkeypatch.setattr(daily, "find_splits", lambda *a: SAVED)
    s = _state(trades={"1": _buy("1155.KL", 10, qty=250, stop=9.3)})
    docs = daily.build_update("bursa", s, datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert docs["latest/risk"]["splits"] == SAVED
    p = daily.tracked(s)["1155.KL"]["paper"]
    assert (p["qty"], p["avg_cost"], p["stop"]) == (500, 5.0, 4.65)
    assert s["trades"]["1"]["data"]["qty"] == 250                 # the journal itself is never changed


def test_check_during_the_day_uses_the_saved_split():
    s = _state(trades={"1": _buy("1155.KL", 10, qty=250, stop=9.3)},
               latest={"risk": {"splits": SAVED}})
    assert daily.tracked(s)["1155.KL"]["paper"]["stop"] == 4.65


# ---------------------------------------------------------------- small bonus issues
def bonus(factor, day="2026-01-07", **kw):
    """Bought at 10; the close that day was 10.3, which Yahoo now shows divided by the factor."""
    t = frame(**({"loggedAt": "2026-01-02T10:00:00", "stopAt": "2026-01-02T10:00:00"} | kw))
    close = pd.Series([10.3 / factor], index=pd.to_datetime(["2026-01-02"]))
    return apply_splits(t, find_splits(t, lambda s: close, lambda s: pd.Series({pd.Timestamp(day): factor}))).iloc[0]


@pytest.mark.parametrize("factor", [1.02, 1.05, 1.10, 1.15, 1.25, 1.5, 2.0, 4.0, 0.1])
@pytest.mark.parametrize("stop", [9.3, 8.8])
def test_an_untouched_stop_follows_every_size_of_split(factor, stop):
    t = bonus(factor, stop=stop)
    assert (t["qty"], t["price"], t["stop"]) == pytest.approx((250 * factor, 10 / factor, stop / factor))
    assert not t["check"]


@pytest.mark.parametrize("factor", [1.05, 1.10, 1.15, 1.25])
@pytest.mark.parametrize("stop", [9.3, 8.8])
def test_without_dates_a_small_split_is_followed_but_flagged(factor, stop):
    t = bonus(factor, stop=stop, loggedAt=None, stopAt=None)
    assert (t["qty"], t["stop"]) == pytest.approx((250 * factor, stop / factor)) and t["check"]


def test_a_stop_changed_after_the_split_is_left_alone():
    t = bonus(1.1, stop=9.0, stopAt="2026-01-08T09:00:00")
    assert t["qty"] == pytest.approx(275) and t["stop"] == 9.0 and not t["check"]


def test_a_stop_trailed_up_before_the_split_follows_it():
    t = bonus(2.0, stop=14.0, stopAt="2026-01-06T09:00:00")
    assert t["stop"] == 7.0 and not t["check"]


def test_a_stop_changed_on_the_day_of_the_split_is_flagged_unless_the_app_already_showed_the_split():
    t = bonus(1.1, stop=9.0, stopAt="2026-01-07T08:00:00", stopSplit=1)
    assert t["stop"] == 9.0 and t["check"]
    assert not bonus(1.1, stop=9.0, stopAt="2026-01-07T18:00:00", stopSplit=1.1)["check"]
    assert not bonus(1.1, stop=9.0, loggedAt=None, stopAt="2026-01-07T18:00:00", stopSplit=1.1)["check"]


def test_a_stop_set_between_two_splits_follows_only_the_second():
    t = frame(loggedAt="2026-01-02T10:00:00", stopAt="2026-01-10T10:00:00", stop=4.8)
    two = pd.Series({pd.Timestamp("2026-01-07"): 2.0, pd.Timestamp("2026-02-02"): 1.2})
    t = apply_splits(t, find_splits(t, lambda s: CLOSE, lambda s: two)).iloc[0]
    assert (t["qty"], t["stop"]) == pytest.approx((600, 4.0))


def test_the_same_stop_typed_again_after_the_split_is_not_divided():
    f = find_splits(frame(stopAt="2026-01-02T10:00:00"), lambda s: CLOSE, lambda s: SPLIT)
    assert apply_splits(frame(stopAt="2026-01-07T19:00:00"), f).iloc[0]["stop"] == 9.3


def test_a_whole_quantity_stays_whole():
    assert bonus(1.15, qty=1000.0)["qty"] == 1150


# ---------------------------------------------------------------- the market's own day
def test_a_us_buy_after_midnight_in_malaysia_belongs_to_the_session_before():
    at = "2026-01-06T17:30:00Z"                                # 01:30 on 7 January in Malaysia, 12:30 on the 6th in New York
    assert adjusted(symbol="AAPL", ts=at, loggedAt=at, stopAt=at)["qty"] == 500
    assert adjusted(symbol="1155.KL", ts=at, loggedAt=at, stopAt=at)["qty"] == 250


# ---------------------------------------------------------------- the account on the computer
def account(tmp_path, factor=2.0, qty=1000):
    a = PaperAccount(tmp_path / "t.db", prices=lambda s: CLOSE, splits=lambda s: pd.Series({pd.Timestamp("2026-01-07"): factor}))
    with a._conn() as c:
        c.execute("INSERT INTO trades (ts, market, symbol, side, qty, price, fees, currency, mode, stop) VALUES "
                  "('2026-01-02T10:00:00','bursa','1155.KL','buy',?,2,0,'MYR','paper',1.86)", (qty,))
    return a


def test_the_new_shares_can_be_sold_and_the_position_shows_them(tmp_path):
    a = account(tmp_path)
    p = a.positions().iloc[0]
    assert (p["qty"], p["avg_cost"], p["stop"]) == (2000, 1.0, 0.93) and a.held("1155.KL") == 2000
    a.place("1155.KL", "sell", 2000, 1.05, confirmed=True)
    assert a.held("1155.KL") == 0 and a.trades()["qty"].iloc[0] == 1000


def test_an_odd_lot_from_a_bonus_issue_can_be_sold_whole(tmp_path):
    assert account(tmp_path, 1.05).preview("1155.KL", "sell", 1050, 2)["risk"].ok
    assert not check_order("1155.KL", "sell", 30, 2, 0, 1050).ok


# ---------------------------------------------------------------- telling you
def test_an_unclear_stop_is_flagged_once_on_the_phone():
    s = _state(trades={"1": _buy("AAPL", 10, qty=250, stop=9.3)},
               latest={"risk": {"splits": {"1": SAVED["1"] | {"check": True}}}})
    follow = daily.tracked(s)["AAPL"]
    assert follow["paper"]["check"]
    doc = {"name": "Apple", "symbol": "AAPL", "close": 5.0}
    first = alerts._stock_alerts(doc, follow, {}, None)
    assert [a["kind"] for a in first] == ["split"] and "Check your stop" in first[0]["text"]
    assert alerts._stock_alerts(dict(doc), follow, doc, None) == []


def test_the_flag_goes_when_a_later_buy_sets_the_stop():
    t = pd.concat([frame(market="us", currency="USD", check=True), frame(market="us", currency="USD", check=False)])
    assert not positions_from(t).iloc[0]["check"]
