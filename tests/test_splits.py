"""Share splits and bonus issues after a purchase: Yahoo rescales old prices, the journal does not."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from test_daily import _buy, _state
from tradebot import daily
from tradebot.trading.paper import PaperAccount
from tradebot.trading.splits import apply_splits, find_splits

SPLIT = pd.Series({pd.Timestamp("2026-01-07"): 2.0})
CLOSE = pd.Series([5.0, 5.1, 5.0], index=pd.to_datetime(["2026-01-02", "2026-01-06", "2026-01-07"]))   # rescaled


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
    monkeypatch.setattr(daily, "find_splits", lambda *a: {"1": {"factor": 2.0, "stopWas": 9.3}})
    s = _state(trades={"1": _buy("1155.KL", 10, qty=250, stop=9.3)})
    docs = daily.build_update("bursa", s, datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert docs["latest/risk"]["splits"] == {"1": {"factor": 2.0, "stopWas": 9.3}}
    p = daily.tracked(s)["1155.KL"]["paper"]
    assert (p["qty"], p["avg_cost"], p["stop"]) == (500, 5.0, 4.65)
    assert s["trades"]["1"]["data"]["qty"] == 250                 # the journal itself is never changed


def test_check_during_the_day_uses_the_saved_split():
    s = _state(trades={"1": _buy("1155.KL", 10, qty=250, stop=9.3)},
               latest={"risk": {"splits": {"1": {"factor": 2.0, "stopWas": 9.3}}}})
    assert daily.tracked(s)["1155.KL"]["paper"]["stop"] == 4.65
