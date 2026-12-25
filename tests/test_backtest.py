import numpy as np
import pandas as pd
import pytest
from helpers import frame, uptrend, vcp_stock

from tradebot.analysis.rs import rs_ratings
from tradebot.analysis.trend_template import trend_template
from tradebot.backtest.data import impossible_moves, prepare, split_at_errors
from tradebot.backtest.engine import Rules, bursa_cost, run
from tradebot.backtest.signals import replay, rs_table, stock_features

UP = {"status": "Confirmed Uptrend", "exposure": (0.8, 1.0)}
DOWN = {"status": "Correction", "exposure": (0.0, 0.2)}


def full(df):
    return df.assign(SplitClose=df["Close"], Raw=df["Close"])


def bars(rows):
    idx = pd.bdate_range("2024-01-01", periods=len(rows))
    return full(pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx).assign(Volume=1e6))


def trade(rows, rules=Rules(costs=False), status=UP, **kw):
    df = bars(rows)
    p = {"day": df.index[0], "symbol": "A", "status": status["status"], "score": 1, "rs": 90, "vcp": True,
         "entry": 1.0, "stop": 0.93, "target": 1.2, "close": 0.98, "setup": True, "k": 1.0} | kw
    return run("bursa", {"A": df}, pd.DataFrame([p]), {d: status for d in df.index}, df.index, 100_000, rules)


def random_walks(n=6, bars_=330):
    out = {}
    for i in range(n):
        rng = np.random.default_rng(i)
        out[f"S{i}"] = full(frame(5 * np.exp(np.cumsum(rng.normal(0.0015, 0.012, bars_)))))
    return out


def test_vectorised_checks_match_live_code_on_every_kind_of_day():
    hist = random_walks()
    feats = {s: stock_features(d) for s, d in hist.items()}
    table = rs_table(feats)
    seen = set()
    for i in range(125, 330, 7):
        cut = {s: d.iloc[:i + 1] for s, d in hist.items()}
        live = rs_ratings(cut)
        for s, d in cut.items():
            day = d.index[-1]
            if i >= 129:
                assert table.at[day, s] == live[s]
            tt = trend_template(d, 99)["pass_all"]
            assert bool(feats[s].at[day, "tt7"]) == tt
            seen.add(tt)
    assert seen == {True, False}


def test_replay_ignores_the_future():
    hist = random_walks()
    idx = full(uptrend(330))
    cut = hist["S0"].index[300]
    a = replay("bursa", hist, idx, "2024-06-01", str(cut.date()), workers=1)["proposals"]
    trimmed = {s: d.loc[:cut] for s, d in hist.items()}
    b = replay("bursa", trimmed, idx.loc[:cut], "2024-06-01", workers=1)["proposals"]
    assert len(a) and a.equals(b)


def test_target_stop_and_gap_fills():
    flat = (0.98, 0.99, 0.97, 0.98)
    buy = (0.99, 1.02, 0.98, 1.01)
    t = trade([flat, buy, (1.1, 1.25, 1.1, 1.2)])["trades"].iloc[0]
    assert (t["reason"], t["entry"], t["exit"]) == ("target", 1.0, 1.2)
    t = trade([flat, buy, (0.90, 0.95, 0.88, 0.9)])["trades"].iloc[0]
    assert (t["reason"], t["exit"]) == ("stop", 0.90)  # gapped below the stop
    t = trade([flat, buy, (1.0, 1.3, 0.92, 1.2)])["trades"].iloc[0]
    assert t["reason"] == "stop"  # both touched: assume the worse


def test_order_lasts_one_day_and_does_not_chase():
    flat = (0.98, 0.99, 0.97, 0.98)
    assert trade([flat, flat, (0.99, 1.1, 0.99, 1.1)])["trades"].empty
    assert trade([flat, (1.06, 1.1, 1.05, 1.1), flat])["trades"].empty


def test_no_buys_in_correction_unless_filter_is_off():
    rows = [(0.98, 0.99, 0.97, 0.98), (0.99, 1.02, 0.98, 1.01), (1.0, 1.01, 0.99, 1.0)]
    assert trade(rows, status=DOWN)["trades"].empty
    assert len(trade(rows, Rules(costs=False, market_filter=False), DOWN)["trades"]) == 1


def test_costs_and_money_add_up():
    assert bursa_cost(1_250) == pytest.approx((0.375 + 3 + 0.375) * 1.08 + 2)
    rows = [(0.98, 0.99, 0.97, 0.98), (0.99, 1.02, 0.98, 1.01), (1.1, 1.25, 1.1, 1.2)]
    free, real = trade(rows), trade(rows, Rules())
    assert real["curve"]["equity"].iloc[-1] < free["curve"]["equity"].iloc[-1]
    for r in (free, real):
        assert r["curve"]["equity"].iloc[-1] - 100_000 == pytest.approx(r["trades"]["pnl"].sum())


def test_ma50_exit_sells_next_open():
    up = [(p, p * 1.001, p * 0.999, p) for p in np.linspace(0.9, 0.98, 60)]
    df = bars(up + [(0.99, 1.02, 0.99, 1.01), (0.945, 0.95, 0.94, 0.945), (0.944, 0.95, 0.94, 0.95)])
    p = {"day": df.index[59], "symbol": "A", "status": UP["status"], "score": 1, "vcp": True, "entry": 1.0,
         "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0}
    r = run("bursa", {"A": df}, pd.DataFrame([p]), {d: UP for d in df.index}, df.index, 100_000,
            Rules(exit="ma50", costs=False))
    t = r["trades"].iloc[0]
    assert (t["reason"], t["exit"], t["exit_day"]) == ("below 50-day average", 0.944, df.index[62])


def test_prepare_recovers_quoted_price_before_split_and_dividend():
    idx = pd.date_range("2024-01-01", periods=3)
    raw = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Adj Close": [0.9, 1.0, 1.0],
                        "Volume": 100, "Stock Splits": [0, 2.0, 0]}, index=idx)
    d = prepare(raw)
    assert list(d["Raw"]) == [2.0, 1.0, 1.0]
    assert d["Close"].iloc[0] == pytest.approx(0.9)


def test_history_is_cut_at_impossible_moves_only():
    bad = full(frame([10, 10, 5, 5]))  # an unrecorded 1-for-1 bonus issue
    assert [len(d) for d in split_at_errors({"A": bad}).values()] == [2, 2]
    assert len(impossible_moves(full(frame([0.10, 0.10, 0.21, 0.21])))) == 0  # a real penny-stock jump
    split = bad.assign(Raw=[10, 10, 5, 5], SplitClose=5.0)  # recorded split
    assert len(impossible_moves(split)) == 0


def test_max_step_skips_stocks_with_costly_price_steps():
    rows = [(0.98, 0.99, 0.97, 0.98), (0.99, 1.02, 0.98, 1.01), (1.0, 1.01, 0.99, 1.0)]  # RM1.00: one step is 1%
    assert trade(rows, Rules(max_step=0.007))["trades"].empty
    assert len(trade(rows, Rules(max_step=0.011))["trades"]) == 1
