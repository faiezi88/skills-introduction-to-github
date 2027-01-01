import json

import numpy as np
import pandas as pd
import pytest

from helpers import frame, uptrend, vcp_stock
from tradebot import forecast, fundamentals, study


def _noisy(n=320, seed=1, daily=0.002, vol=0.02):
    return frame(10 * np.exp(np.cumsum(np.random.default_rng(seed).normal(daily, vol, n))))


def _call(df, day, horizon=5, symbol="AAA.KL", **kw):
    c = forecast.market_call(df, "bursa", symbol, made=str(df.index[day].date()), horizon=horizon)
    return c | {"points": [["A sign", 1]], "lean": "No clear lean"} | kw


def test_market_call_uses_nothing_after_the_day_it_is_made():
    df = _noisy()
    early = forecast.market_call(df.iloc[:250], "us", "AAA")
    assert early == forecast.market_call(df, "us", "AAA", made=early["made"])
    assert early["low"] < early["start"] < early["high"] and 0.4 < early["p"] < 0.65


def test_market_call_needs_prices_and_a_known_horizon():
    assert forecast.market_call(_noisy(50), "us", "AAA") is None
    assert forecast.market_call(None, "us", "AAA") is None
    assert forecast.market_call(_noisy(), "us", "AAA", horizon=21) is None
    assert forecast.market_call(frame([1.0] * 300), "us", "AAA") is None     # never moved


def test_an_index_and_bitcoin_have_their_own_history():
    assert forecast.base_rate("us", "^GSPC", 20) > forecast.base_rate("us", "AAA", 20)
    assert forecast.base_rate("crypto", "BTC/MYR", 5) == forecast.base_rate("crypto", "BTC-USD", 5)


def test_wider_range_for_a_wilder_stock_and_a_longer_time():
    calm, wild = (forecast.market_call(_noisy(vol=v), "us", "AAA") for v in (0.01, 0.03))
    assert (wild["high"] - wild["low"]) / wild["start"] > 2 * (calm["high"] - calm["low"]) / calm["start"]
    far = forecast.market_call(_noisy(vol=0.01), "us", "AAA", horizon=20)
    assert far["high"] > calm["high"] and far["low"] < calm["low"]


def test_first_touch_counts_whichever_comes_first():
    paths = np.array([[1.0, 1.2, 0.8], [0.8, 1.2, 1.2], [1.0, 1.0, 1.0]])
    up, down = forecast.first_touch(paths, 1.1, 0.9)
    assert up.tolist() == [True, False, False] and down.tolist() == [False, True, False]
    up, down = forecast.first_touch(paths, None, 0.9)
    assert not up.any() and down.tolist() == [True, True, False]


def test_a_call_is_saved_once_and_never_changed(tmp_path):
    df = _noisy()
    c = _call(df, 250)
    assert len(forecast.record_calls([c, c], tmp_path)) == 1
    assert forecast.record_calls([c | {"p": 0.99}], tmp_path) == []
    with (tmp_path / "calls.jsonl").open("a") as f:          # an edit smuggled in as a new line is ignored
        f.write(json.dumps(c | {"p": 0.99}) + "\n")
    assert [x["p"] for x in forecast.load_calls(tmp_path)] == [c["p"]]


def test_no_overlapping_call_until_the_first_is_finished(tmp_path):
    df = _noisy()
    forecast.record_calls([_call(df, 250)], tmp_path)
    assert forecast.record_calls([_call(df, 252)], tmp_path) == []
    assert len(forecast.record_calls([_call(df, 252, 20)], tmp_path)) == 1     # another length is another question
    assert len(forecast.score_due(tmp_path, {"AAA.KL": df.iloc[:256]}, "2025-01-10")) == 1
    assert len(forecast.record_calls([_call(df, 255)], tmp_path)) == 1


def test_scored_only_when_due_and_only_once(tmp_path):
    df = _noisy()
    c = _call(df, 250)
    forecast.record_calls([c], tmp_path)
    today = str(df.index[255].date())
    assert forecast.score_due(tmp_path, {"AAA.KL": df.iloc[:255]}, today) == []      # 4 sessions later
    r, = forecast.score_due(tmp_path, {"AAA.KL": df}, today)
    close = df["Close"]
    assert r["ret"] == pytest.approx(close.iloc[255] / close.iloc[250] - 1) and r["end"] == today
    assert r["brier"] == pytest.approx((c["p"] - r["up"]) ** 2)
    assert forecast.score_due(tmp_path, {"AAA.KL": df}, today) == []


def test_waits_for_the_index_price_of_the_last_day(tmp_path):
    df = _noisy()
    forecast.record_calls([_call(df, 250)], tmp_path)
    frames = {"AAA.KL": df, "^KLSE": uptrend(320).iloc[:254]}
    assert forecast.score_due(tmp_path, frames, str(df.index[256].date())) == []
    r, = forecast.score_due(tmp_path, frames | {"^KLSE": uptrend(320)}, str(df.index[256].date()))
    assert r["idx"] == pytest.approx(1.003 ** 5 - 1) and r["beat"] == (r["ret"] > r["idx"])


def test_a_split_after_the_call_does_not_change_the_result(tmp_path):
    df = _noisy()
    c = _call(df, 250, buy=float(df["Close"].iloc[250]) * 1.01, stop=float(df["Close"].iloc[250]) * 0.9, pBuy=0.5, pStop=0.2)
    halved = df.copy()
    halved[["Open", "High", "Low", "Close"]] /= 2
    today = pd.Timestamp("2025-06-01")
    a, b = (forecast.score(c, d, None, today) for d in (df, halved))
    assert a["ret"] == pytest.approx(b["ret"]) and (a["inRange"], a["first"]) == (b["inRange"], b["first"])


def test_a_suspended_stock_is_closed_without_a_score(tmp_path):
    df = _noisy()
    forecast.record_calls([_call(df, 250)], tmp_path)
    r, = forecast.score_due(tmp_path, {"AAA.KL": df.iloc[:252]}, "2026-01-01")
    assert "unscored" in r and forecast.finished(tmp_path) == []
    assert forecast.scorecard(tmp_path, "bursa")["unscored"] == 1


def test_reasons_tell_market_stock_and_noise_apart():
    df = _noisy()
    c = _call(df, 250) | {"vol": 0.01}
    bars = frame([10, 10.1, 10.2, 10.3, 10.4, 10.6])

    def why(ret, idx, **kw):
        return " ".join(forecast.explain(c | kw, {"ret": ret, "idx": idx, "end": "2025-01-10"}, bars))

    assert "mostly chance" in why(0.002, 0.03)
    assert "whole market" in why(0.06, 0.04)
    assert "the stock itself" in why(0.06, -0.01)
    assert "results were expected" in why(0.06, 0.0, made="2025-01-01", results="2025-01-05")


def _done(n, weeks, up, p=0.6, base=0.5):
    days = pd.date_range("2025-01-06", periods=weeks, freq="7D")
    return [{"made": str(days[i % weeks].date()), "up": up(i), "p": p, "base": base, "brier": (p - up(i)) ** 2, "brierBase": (base - up(i)) ** 2,
             "inRange": True, "ret": 0.0} for i in range(n)]


def test_no_verdict_before_enough_calls_and_periods():
    assert "Too early" in forecast.verdict(_done(49, 10, lambda i: 1))
    assert "Too early" in forecast.verdict(_done(200, 7, lambda i: 1))       # one lucky month is not 200 cases
    assert "beat the simple guess" in forecast.verdict(_done(200, 10, lambda i: int(i // 10 % 10 < 9)))
    assert "No clear difference" in forecast.verdict(_done(200, 10, lambda i: int((i % 10) % 2 == 0)))


def test_twenty_session_calls_need_far_more_time():
    rows = [r | {"horizon": 20} for r in _done(200, 10, lambda i: 1)]
    assert forecast.periods(rows) <= 3 and "Too early" in forecast.verdict(rows)


def test_a_sign_is_judged_against_the_others_of_the_same_week():
    """In a rising market every stock gains, which says nothing about the sign."""
    rng = np.random.default_rng(0)
    rows = [r | {"id": str(i), "ret": 0.05 + rng.normal(0, 0.01), "points": []} for i, r in enumerate(_done(400, 12, lambda i: 1))]
    half = rows[::2] if len(rows) else []
    x = forecast.lesson("useless", rows[:200], rows)
    assert x["verdict"].startswith("no clear") and x["up"] == 1
    good = [r | {"ret": r["ret"] + 0.05} for r in rows[:200]]
    assert forecast.lesson("useful", good, good + rows[200:])["verdict"].startswith("did better")
    assert forecast.lesson("all", rows, rows)["against"] is None and half


def _row(df, **kw):
    c = float(df["Close"].iloc[-1])
    return {"symbol": "AAA.KL", "name": "AAA", "action": "WATCH", "entry": round(c * 1.04, 3), "stop": round(c * 0.95, 3), "rs": 95.0, "tt_passed": 8,
            "reading": {"pattern": None, "stage": None, "candles": []}} | kw


def test_study_has_chart_prediction_and_text(monkeypatch):
    df = vcp_stock()
    doc, calls = study.study(df, "bursa", _row(df), "Correction", {})
    f = doc["forecast"]
    assert [c["horizon"] for c in calls] == [5, 20] and len(f["bands"]["q50"]) == study.STEPS + 1
    assert all(f["bands"][q][0] == pytest.approx(float(df["Close"].iloc[-1]), rel=1e-3) for q in f["bands"])
    assert len(doc["bars"]["c"]) == study.BARS and doc["technical"] and "missing" in doc["company"]["text"][0]
    assert 0 <= f["pBuy"] + f["pStop"] <= 1
    json.dumps(calls, allow_nan=False)


def test_signs_move_the_odds_by_a_little_only():
    df = _noisy()
    many = [(f"sign {i}", 1) for i in range(12)]
    _, up = study.predict(df, "bursa", _row(df), many)
    _, down = study.predict(df, "bursa", _row(df), [(t, -1) for t, _ in many])
    _, none = study.predict(df, "bursa", _row(df), [])
    assert up[0]["p"] == pytest.approx(up[0]["base"] + study.MOST) and down[0]["p"] == pytest.approx(down[0]["base"] - study.MOST)
    assert [x[0]["lean"].split()[1] for x in (up, down, none)] == ["better", "weaker", "weaker"]
    assert up[0]["pBuy"] == down[0]["pBuy"] and up[0]["high"] == down[0]["high"]      # the signs never move the odds shown


def test_a_stock_past_its_buy_point_gets_only_the_downside():
    df = _noisy()
    close = float(df["Close"].iloc[-1])
    _, calls = study.predict(df, "bursa", _row(df, entry=close * 0.98, stop=close * 1.01), [])
    assert calls[0]["buy"] is None and calls[0]["pBuy"] is None and calls[0]["stop"] < close and calls[0]["stopKind"] == "support"


def test_stocks_with_a_late_price_get_no_prediction():
    df = _noisy()
    rows = [_row(df), _row(df) | {"symbol": "OLD.KL"}]
    docs, calls = study.studies("bursa", rows, {"AAA.KL": df, "OLD.KL": df.iloc[:-1]}, None, str(df.index[-1].date()))
    assert {c["symbol"] for c in calls} == {"AAA.KL"} and [s["symbol"] for s in docs["latest/study-bursa-1"]["stocks"]] == ["AAA.KL"]


def test_no_call_after_a_later_session_has_closed():
    call = {"market": "bursa", "symbol": "AAA.KL", "made": "2026-12-24"}           # a Thursday; Friday is a holiday
    at = lambda t: pd.Timestamp(t, tz="Asia/Kuala_Lumpur")
    assert study.in_time(call, at("2026-12-24 17:50")) and study.in_time(call, at("2026-12-28 09:00"))
    assert not study.in_time(call, at("2026-12-28 17:50"))
    coin = {"market": "crypto", "symbol": "BTC-USD", "made": "2026-12-27"}
    assert study.in_time(coin, at("2026-12-28 17:50")) and not study.in_time(coin, at("2026-12-29 08:30"))


def test_a_delisted_stock_does_not_stop_the_daily_study(tmp_path, monkeypatch):
    from tradebot.config import SETTINGS
    from tradebot.data import providers

    df = _noisy()

    class Source:
        def bulk_history(self, symbols):
            return {"AAA.KL": df}

        def history(self, s, period=None):
            if s == "GONE.KL":
                raise AttributeError("no such symbol")
            return df

    monkeypatch.setattr(SETTINGS, "demo", False)
    monkeypatch.setattr(study, "get_provider", lambda m: Source())
    monkeypatch.setattr(study, "bitcoin", lambda b, f: ({}, []))
    monkeypatch.setattr(study.fundamentals, "fetch", lambda s: {})
    as_of = str(df.index[-1].date())
    for name, d in (("bursa", {"asOf": as_of, "demo": False, "proposals": [_row(df)]}), ("btc", {}), ("overview", {"markets": {}})):
        (tmp_path / f"latest__{name}.json").write_text(json.dumps(d))
    forecast.record_calls([_call(df, 250, symbol="GONE.KL")], tmp_path / "rec")
    docs, n = study.run("bursa", tmp_path, tmp_path / "rec")
    assert n["stocks"] == 1 and n["saved"] == 0 and n["late"] > 0          # test prices are old, so nothing may be saved
    assert "unscored" in forecast.load_results(tmp_path / "rec")[f"{df.index[250].date()}-bursa-GONE.KL-5"]
    assert providers._clean(None).index.normalize().empty


def _company(**kw):
    q = pd.date_range("2025-03-31", periods=5, freq="QE")
    return {"q_sales": pd.Series([100.0, 100, 100, 100, 130], q), "q_profit": pd.Series([10.0, 10, 10, 10, 14], q), "q_eps": pd.Series([0.1, 0.1, 0.1, 0.1, 0.14], q),
            "equity": 200.0, "debt": 20.0, "cash": 5.0, "currency": "MYR", "accounts": "MYR", "results": "2026-05-20", "market_cap": 440.0} | kw


def test_company_numbers_in_words():
    a = fundamentals.assess(_company(), 4.4, "2026-05-01")
    text = " ".join(a["text"])
    assert ("Quarterly profit up 25% or more", 1) in a["points"] and ("Quarterly sales up 20% or more", 1) in a["points"]
    assert "up 40% from a year earlier" in text and "P/E 10" in text and "Return on equity 22%" in text and a["results"] == "2026-05-20"


def test_no_pe_across_currencies_and_no_points_from_old_accounts():
    assert "P/E" not in " ".join(fundamentals.assess(_company(accounts="USD"), 4.4, "2026-05-01")["text"])
    assert fundamentals.assess(_company(debt=900.0), 4.4, "2027-05-01")["points"] == [("Debt above 1.5 times equity", -1)]
    assert "P/E left out" in " ".join(fundamentals.assess(_company(market_cap=4400.0), 4.4, "2026-05-01")["text"])
    loss = _company(q_profit=pd.Series([-1.0], [pd.Timestamp("2026-03-31")]))
    assert ("Loss-making quarter", -1) in fundamentals.assess(loss, 4.4, "2026-05-01")["points"]


def test_sales_and_profit_come_from_the_same_quarter():
    f = _company()
    f["q_profit"], f["q_eps"] = f["q_profit"].iloc[:-1], None                     # earnings for the newest quarter are missing
    a = fundamentals.assess(f, 4.4, "2026-05-01")
    assert "Quarter to 31 Dec 2025: sales RM100, no comparison" in a["text"][0]
    assert "Quarterly sales up 20% or more" not in dict(a["points"])
    f = _company()
    f["q_sales"].iloc[2] = 900.0                                                  # a full year put in one quarter
    assert a["quarters"][-1]["end"] == "2025-12-31" and fundamentals.assess(f, 4.4, "2026-05-01")["quarters"][2]["sales"] is None
