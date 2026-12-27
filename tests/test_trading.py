import numpy as np
import pytest

from tradebot.config import SETTINGS
from tradebot.strategy.proposals import build_proposal, size_position
from tradebot.trading.paper import OrderRejected, PaperAccount
from tradebot.trading.risk import check_order, market_of
from helpers import vcp_stock


@pytest.fixture
def acct(tmp_path):
    return PaperAccount(tmp_path / "t.db")


def test_market_of():
    assert market_of("1155.KL") == "bursa"
    assert market_of("AAPL") == "us"
    assert market_of("BTC/MYR") == "crypto"


def test_bursa_lot_size_enforced():
    r = check_order("1155.KL", "buy", 150, 10, cash=1e6, held=0, stop=9.5)
    assert not r.ok and any("board lots" in e for e in r.errors)


def test_stop_above_price_rejected():
    assert not check_order("AAPL", "buy", 1, 100, 1e6, 0, stop=101).ok


def test_no_stop_warns():
    r = check_order("AAPL", "buy", 1, 100, 1e6, 0, stop=None)
    assert r.ok and any("stop" in w for w in r.warnings)


def test_requires_confirmation(acct):
    with pytest.raises(OrderRejected):
        acct.place("AAPL", "buy", 1, 100, 95)


def test_buy_sell_cycle(acct):
    acct.place("AAPL", "buy", 10, 100, 93, confirmed=True)
    assert acct.cash("USD") == pytest.approx(5000 - 1000 - 1.42)  # USD1.42 in fees
    acct.place("AAPL", "sell", 10, 120, confirmed=True)
    pos = acct.positions()
    row = pos[pos["symbol"] == "AAPL"].iloc[0]
    assert row["qty"] == 0 and row["realised"] == pytest.approx(200 - 1.42 - 1.52)
    assert acct.cash("USD") == pytest.approx(5200 - 1.42 - 1.52)


def test_cannot_oversell_or_overspend(acct):
    with pytest.raises(OrderRejected):
        acct.place("AAPL", "sell", 1, 100, confirmed=True)
    with pytest.raises(OrderRejected):
        acct.place("AAPL", "buy", 1000, 100, 93, confirmed=True)


def test_manual_log_separate_from_paper(acct):
    acct.place("1155.KL", "buy", 100, 9.8, 9.1, mode="manual", confirmed=True)
    assert acct.cash("MYR") == pytest.approx(10_000)
    assert acct.held("1155.KL", "manual") == 100 and acct.held("1155.KL", "paper") == 0


def test_size_position_risk_and_lots():
    shares, risk = size_position(10.0, 9.3, capital=10_000, lot=100, exposure=1.0,
                                 risk_per_trade=0.01, max_position_pct=0.25)
    assert shares % 100 == 0 and risk <= 100 + 1e-9 and shares == 100
    assert size_position(10, 11, 10_000, 1, 1.0)[0] == 0


def test_build_proposal_for_vcp():
    up = {"status": "Confirmed Uptrend", "exposure": (0.8, 1.0)}
    p = build_proposal("us", "TEST", "Test", "?", vcp_stock(), 95, up, {})
    assert p is not None and p.action == "BUY SETUP" and p.vcp
    assert p.stop < p.entry and p.stop_pct <= 0.08 + 1e-9
    corr = {"status": "Correction", "exposure": (0.0, 0.2)}
    assert build_proposal("us", "TEST", "Test", "?", vcp_stock(), 95, corr, {}).action.startswith("WATCH")


def test_a_stock_far_above_its_50_day_average_is_labelled_extended(monkeypatch):
    up, corr = {"status": "Confirmed Uptrend", "exposure": (0.8, 1.0)}, {"status": "Correction", "exposure": (0.0, 0.2)}
    df = vcp_stock()
    above = float(df["Close"].iloc[-1] / df["Close"].tail(50).mean() - 1)
    make = lambda status: build_proposal("us", "T", "T", "?", df, 95, status, {})
    normal = make(up)
    assert normal.action == "BUY SETUP" and normal.shares > 0
    monkeypatch.setattr(SETTINGS, "max_above_ma50", above - 0.001)
    p = make(up)
    assert p.action.startswith("EXTENDED") and "above its 50-day average" in str(p.reasons)
    assert (p.entry, p.stop, p.score, p.vcp, p.shares) == (normal.entry, normal.stop, normal.score, normal.vcp, normal.shares)
    assert make(corr).action.startswith("WATCH")
    monkeypatch.setattr(SETTINGS, "max_above_ma50", above + 0.001)
    assert make(up).action == "BUY SETUP"
    monkeypatch.setattr(SETTINGS, "max_above_ma50", 0)
    assert make(up).action == "BUY SETUP"


def test_scan_demo_runs():
    from tradebot.strategy.proposals import scan

    df, m = scan("bursa", min_tt=7)
    assert m["universe"] > 0 and {"symbol", "action", "entry", "stop", "shariah"} <= set(df.columns)


def test_only_us_buy_setups_carry_the_backtest_warning():
    up, corr = {"status": "Confirmed Uptrend"}, {"status": "Correction"}
    us = build_proposal("us", "T", "T", "?", vcp_stock(), 95, up, {})
    assert us.action == "BUY SETUP" and us.reasons[0].startswith("BACKTEST WARNING")
    assert "BACKTEST" not in str(build_proposal("us", "T", "T", "?", vcp_stock(), 95, corr, {}).reasons)
    assert "BACKTEST" not in str(build_proposal("bursa", "T", "T", "?", vcp_stock(), 95, up, {}).reasons)


def test_paper_fees_match_the_backtest():
    from tradebot.backtest.engine import bursa_cost
    from tradebot.trading.fees import order_fee

    assert order_fee("bursa", 2_500, 1_000) == round(bursa_cost(2_500), 2)
    assert 2 * order_fee("bursa", 2_500, 1_000) / 2_500 == pytest.approx(0.0063, abs=0.0002)  # a round trip
    assert 2 * order_fee("bursa", 1_250, 1_000) / 1_250 == pytest.approx(0.0097, abs=0.0002)
    assert order_fee("us", 1_000, 10) == pytest.approx(1.42, abs=0.01)
    assert order_fee("us", 1_000, 10, sell=True) > order_fee("us", 1_000, 10)
    assert order_fee("crypto", 1_000, 0.01) == pytest.approx(6.0)


def test_an_order_without_a_real_quantity_or_price_is_refused():
    for qty, price in ((float("nan"), 1.0), (100, float("nan")), (0, 1.0)):
        assert not check_order("1155.KL", "buy", qty, price, cash=10_000, held=0, stop=0.9).ok


def test_tiny_price_differences_do_not_change_a_proposal():
    """Two Yahoo downloads differ in the 7th digit; equal highs and exact 3% swings must not turn on that."""
    up = {"status": "Confirmed Uptrend", "exposure": (0.8, 1.0)}
    base, cols, rng = vcp_stock(), ["Open", "High", "Low", "Close"], np.random.default_rng(1)
    base[cols] = (base[cols] / 100 / 0.005).round() * 0.005  # a low-priced Bursa stock: many equal highs and lows
    want = build_proposal("bursa", "TEST", "Test", "?", base, 95, up, {}, 5)
    assert want
    for _ in range(50):
        noisy = base.copy()
        noisy[cols] *= 1 + rng.uniform(-1e-7, 1e-7, noisy[cols].shape)
        assert build_proposal("bursa", "TEST", "Test", "?", noisy, 95, up, {}, 5) == want
