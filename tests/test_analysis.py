from helpers import downtrend, frame, uptrend, vcp_stock

from tradebot.analysis.canslim import canslim
from tradebot.analysis.indicators import rsi
from tradebot.analysis.market import assess_market, distribution_days
from tradebot.analysis.rs import rs_ratings
from tradebot.analysis.trend_template import trend_template
from tradebot.analysis.vcp import detect_vcp, zigzag


def test_trend_template_uptrend_passes_all():
    tt = trend_template(uptrend(), rs_rating=90)
    assert tt["pass_all"], tt["checks"]


def test_trend_template_low_rs_fails_one():
    tt = trend_template(uptrend(), rs_rating=50)
    assert tt["passed"] == 7 and not tt["checks"]["RS rating >= 70"]


def test_trend_template_downtrend_fails():
    assert trend_template(downtrend(), rs_rating=90)["passed"] <= 2


def test_trend_template_short_history():
    assert trend_template(uptrend(n=100), 90)["passed"] == 0


def test_rs_ratings_rank_order():
    r = rs_ratings({"UP": uptrend(), "FLAT": uptrend(daily=0.0), "DOWN": downtrend()})
    assert r["UP"] > r["FLAT"] > r["DOWN"]
    assert all(1 <= v <= 99 for v in r.values())


def test_zigzag_alternates():
    df = vcp_stock()
    piv = zigzag(df["High"], df["Low"], 0.03)
    kinds = [p[2] for p in piv]
    assert all(a != b for a, b in zip(kinds, kinds[1:]))


def test_vcp_detected():
    v = detect_vcp(vcp_stock())
    assert v["is_vcp"], v
    depths = [c["depth"] for c in v["contractions"]]
    assert len(depths) >= 3 and depths[0] > depths[-1]
    assert v["stop"] < v["pivot"]


def test_vcp_not_in_straight_trend():
    assert not detect_vcp(uptrend())["is_vcp"]


def test_rsi_bounds():
    r = rsi(uptrend()["Close"])
    assert r.iloc[-1] > 70 and r.between(0, 100).all()


def test_market_uptrend_and_correction():
    assert assess_market(uptrend(), "x")["status"] == "Confirmed Uptrend"
    assert assess_market(downtrend(), "x")["status"] == "Correction"


def test_distribution_days_counted():
    close = [100 + i * 0.1 for i in range(30)]
    vol = [1_000_000] * 30
    close[-3], vol[-3] = close[-4] * 0.99, 2_000_000  # down 1% on higher volume
    assert len(distribution_days(frame(close, vol))) == 1


def test_canslim_missing_data_is_none():
    cs = canslim(uptrend(), {}, rs_rating=90, market_status="Confirmed Uptrend")
    assert cs["letters"]["C"] is None and cs["letters"]["L"] is True and cs["letters"]["M"] is True
    assert cs["known"] == 4
