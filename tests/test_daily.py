import json
from datetime import datetime, timezone

import pytest

from helpers import downtrend, frame, uptrend
from tradebot import daily
from tradebot.config import SETTINGS


def _state(**kw):
    return {c: {i: {"data": d, "version": 3} for i, d in kw.get(c, {}).items()} for c in daily.COLLECTIONS}


def _buy(symbol, price, mode="paper", qty=100, stop=None, at="2026-01-01T00:00:00Z"):
    return {"symbol": symbol, "side": "buy", "qty": qty, "price": price, "stop": stop, "mode": mode, "at": at}


@pytest.fixture(autouse=True)
def _keep_settings(monkeypatch):
    monkeypatch.setattr(SETTINGS, "capital", dict(SETTINGS.capital))
    monkeypatch.setattr(SETTINGS, "risk_per_trade", SETTINGS.risk_per_trade)


def test_load_state_reads_lists_and_lines(tmp_path):
    (tmp_path / "trades.json").write_text('{"id":"a","data":{"x":1},"version":2}\n{"id":"b","data":{},"version":1}\n')
    (tmp_path / "decisions.json").write_text('[{"id":"c","data":{"y":1},"version":5}]')
    s = daily.load_state(tmp_path)
    assert set(s["trades"]) == {"a", "b"} and s["decisions"]["c"]["version"] == 5 and s["stocks"] == {}


def test_load_state_refuses_garbage(tmp_path):
    (tmp_path / "trades.json").write_text("error: not signed in")
    with pytest.raises(json.JSONDecodeError):
        daily.load_state(tmp_path)


def test_stop_hit_is_first_and_needs_action():
    df = uptrend()
    last = float(df["Close"].iloc[-1])
    r = daily.assess_stock(df, 90, {"avg_cost": last * 1.1, "stop": last * 1.01}, None)
    assert r["level"] == "act" and r["headline"] == "Stop hit"


def test_profit_and_missing_stop_are_both_reported():
    df = uptrend()
    r = daily.assess_stock(df, 90, {"avg_cost": float(df["Close"].iloc[-1]) / 1.3, "stop": None}, None)
    assert r["level"] == "look" and len(r["notes"]) == 2


def test_breakout_needs_volume():
    close = [10.0] * 299 + [10.2]
    quiet = daily.assess_stock(frame(close), 90, None, {"action": "watch", "entry": 10.1, "stop": 9.5})
    loud = daily.assess_stock(frame(close, [1e6] * 299 + [2e6]), 90, None, {"action": "watch", "entry": 10.1, "stop": 9.5})
    assert quiet["level"] == "look" and loud["level"] == "act"


def test_near_buy_point_and_failed_setup():
    df = frame([10.0] * 300)
    d = {"action": "watch", "stop": 9.0}
    assert daily.assess_stock(df, 90, None, {**d, "entry": 10.2})["headline"] == "Near buy point"
    assert daily.assess_stock(df, 90, None, {**d, "entry": 12.0, "stop": 11.0})["headline"] == "Setup failed"


def test_downtrend_without_a_plan():
    assert daily.assess_stock(downtrend(), 10, None, None)["headline"] == "Downtrend"


def test_tracked_keeps_modes_apart_and_drops_closed():
    s = _state(trades={"1": _buy("1155.KL", 10, stop=9.3), "2": _buy("1155.KL", 11, mode="manual"),
                       "3": _buy("AAPL", 5, qty=1), "4": {**_buy("AAPL", 6, qty=1, at="2026-01-02T00:00:00Z"), "side": "sell"}},
               decisions={"d": {"symbol": "7277.KL", "action": "skip", "at": "2026-01-01"}})
    t = daily.tracked(s)
    assert t["1155.KL"]["paper"]["stop"] == 9.3 and t["1155.KL"]["manual"]["stop"] is None
    assert "paper" not in t["AAPL"] and t["7277.KL"]["decision"]["action"] == "skip"


def test_update_covers_every_followed_stock_and_carries_versions(tmp_path):
    s = _state(trades={"1": _buy("1155.KL", 1, stop=0.9), "2": _buy("BTC/MYR", 1, qty=0.1)},
               decisions={"d": {"symbol": "9999.KL", "action": "watch", "at": "2026-01-01"},
                          "u": {"symbol": "AAPL", "action": "watch", "at": "2026-01-01"}},
               settings={"main": {"capitalMYR": 50000, "riskPct": 2}},
               latest={"bursa": {"asOf": "2020-01-01", "proposals": [{"symbol": "GONE.KL"}]}})
    docs = daily.build_update("bursa", s, datetime(2026, 11, 1, tzinfo=timezone.utc))
    assert {"stocks/1155.KL", "stocks/9999.KL", "stocks/BTC-MYR", "latest/bursa", "latest/btc", "latest/overview"} <= set(docs)
    assert "stocks/AAPL" not in docs                      # updated by the US run instead
    assert "GONE.KL" in docs["latest/bursa"]["dropped"] and docs["latest/bursa"]["demo"]
    assert SETTINGS.capital["MYR"] == 50000 and SETTINGS.risk_per_trade == 0.02
    files = {f["path"]: f for f in json.loads(daily.write_update(docs, s, tmp_path).read_text())}
    assert files["latest/bursa"]["ifVersion"] == 3 and "ifVersion" not in files["stocks/1155.KL"]
    assert "Bursa Malaysia" in daily.summary(docs, "bursa")


def test_rerun_of_same_session_keeps_new_flags():
    first = daily.build_update("bursa", _state(latest={"bursa": {"asOf": "2020-01-01", "proposals": []}}))
    again = daily.build_update("bursa", _state(latest={"bursa": first["latest/bursa"]}))
    flags = lambda d: [(p["symbol"], p["isNew"]) for p in d["latest/bursa"]["proposals"]]
    assert flags(first) == flags(again) and not again["latest/bursa"]["newSession"]


def test_no_prices_writes_nothing(monkeypatch):
    monkeypatch.setattr(daily, "scan", lambda m: (None, {"status": None}))
    with pytest.raises(RuntimeError):
        daily.build_update("bursa", _state())


def test_bitcoin_is_never_left_in_dollars(monkeypatch):
    class P:
        def __init__(self, rate): self.rate = rate
        def history(self, s, period=None):
            return frame([100.0] * 300) if s == "BTC-USD" else self.rate

    monkeypatch.setattr(SETTINGS, "demo", False)
    monkeypatch.setattr(daily, "luno_last", lambda: None)
    monkeypatch.setattr(daily, "get_provider", lambda m: P(frame([4.0] * 30)))
    df, cur, _ = daily.btc_history()
    assert cur == "MYR" and df["Close"].iloc[-1] == pytest.approx(400)
    monkeypatch.setattr(daily, "get_provider", lambda m: P(frame([])))
    assert daily.btc_history()[0].empty


# ---------------------------------------------------------------- chart readings (remarks only)
def test_readings_do_not_touch_the_proposals():
    docs = daily.build_update("bursa", _state())
    props, _ = daily.scan("bursa")
    rows = docs["latest/bursa"]["proposals"]
    assert rows and all(r["reading"]["text"] for r in rows)
    for r, p in zip(rows, props.to_dict("records")):
        assert {k: r[k] for k in ("symbol", "action", "score", "entry", "stop", "shares")} == daily._clean(
            {k: p[k] for k in ("symbol", "action", "score", "entry", "stop", "shares")})


def test_every_listed_stock_is_logged_once_and_never_recalculated():
    first = daily.build_update("bursa", _state())
    day = next(k for k in first if k.startswith("days/"))
    listed = first[day]["readings"]
    assert len(listed) == first["latest/bursa"]["found"]
    old = {**first[day], "readings": {"SAVED.KL": {}}}
    again = daily.build_update("bursa", _state(days={day.split("/")[1]: old}))
    s0 = next(iter(listed))
    assert again[day]["readings"] == {**listed, "SAVED.KL": {}}
    old["readings"] = {s0: {"pattern": "kept"}}
    third = daily.build_update("bursa", _state(days={day.split("/")[1]: old}))
    assert third[day]["readings"][s0] == {"pattern": "kept"}


def test_a_stock_without_a_price_for_the_day_is_not_logged(monkeypatch):
    props, status = daily.scan("bursa")
    late = props["symbol"].iloc[0]
    provider = daily.get_provider("stock")
    real = provider.bulk_history
    monkeypatch.setattr(type(provider), "bulk_history",
                        lambda self, symbols, *a: {s: d.iloc[:-1] if s == late else d for s, d in real(symbols, *a).items()})
    monkeypatch.setattr(daily, "scan", lambda m: (props, status))
    docs = daily.build_update("bursa", _state())
    saved = docs[f"days/{status['as_of']}-bursa"]["readings"]
    assert late not in saved and len(saved) == len(props) - 1


def test_followed_stock_gets_a_reading_and_warnings_only_when_held(monkeypatch):
    seen = {}
    real = daily.read_chart
    monkeypatch.setattr(daily, "read_chart", lambda df, m, i=None, held=False: seen.update({len(seen): (m, held)}) or real(df, m, i, held))
    s = _state(trades={"1": _buy("1155.KL", 1, stop=0.9), "2": _buy("BTC/MYR", 1, qty=0.1)},
               decisions={"d": {"symbol": "5347.KL", "action": "watch", "at": "2026-01-01"}})
    docs = daily.build_update("bursa", s)
    assert docs["stocks/1155.KL"]["reading"]["text"] and docs["stocks/5347.KL"]["reading"]["text"]
    assert docs["latest/btc"]["reading"]["text"]
    assert ("bursa", True) in seen.values() and ("bursa", False) in seen.values() and ("crypto", True) in seen.values()


def test_a_reading_that_fails_does_not_stop_the_update(monkeypatch):
    def broken(*a, **k):
        raise ValueError("bad bar")
    monkeypatch.setattr(daily, "read_chart", broken)
    docs = daily.build_update("bursa", _state())
    assert docs["latest/bursa"]["proposals"][0]["reading"]["text"] == ["The chart could not be read today."]


def test_stocks_beyond_the_app_list_get_their_chart_reading_too(monkeypatch):
    monkeypatch.setattr(daily, "TOP_PROPOSALS", 2)
    docs = daily.build_update("bursa", _state())
    main = docs["latest/bursa"]
    parts = [d for p, d in docs.items() if p.startswith("latest/charts-bursa-")]
    rest = [s for d in parts for s in d["stocks"]]
    assert all(d["asOf"] == main["asOf"] for d in parts) and len(main["proposals"]) == 2
    assert len(rest) == main["found"] - 2
    assert not {p["symbol"] for p in main["proposals"]} & {s["symbol"] for s in rest}
    for s in rest:
        assert s["text"] and s["name"] and len(s["close"]) == daily.SMALL_BARS
        assert s["from"] is None or 0 <= s["from"] < daily.SMALL_BARS


def test_many_passing_stocks_stay_within_the_document_limit(monkeypatch):
    monkeypatch.setattr(daily, "TOP_PROPOSALS", 1)
    monkeypatch.setattr(daily, "CHARTS_PER_DOC", 2)
    docs = daily.build_update("bursa", _state())
    parts = [d["stocks"] for p, d in docs.items() if p.startswith("latest/charts-")]
    assert len(parts) > 1 and all(0 < len(p) <= 2 for p in parts)
    assert sum(map(len, parts)) == docs["latest/bursa"]["found"] - 1
    assert max(len(json.dumps(r)) for p in parts for r in p) * 120 < 256_000
