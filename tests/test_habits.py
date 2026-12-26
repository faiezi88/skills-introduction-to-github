import pandas as pd
import pytest
from test_backtest import UP, bars, trade

from tradebot.backtest.engine import Rules, run
from tradebot.backtest.habits import CURRENT, HABITS, compare, shuffled, verdicts

FLAT = (0.98, 0.99, 0.97, 0.98)
BUY = (0.99, 1.02, 0.98, 1.01)


def only(rows, **rule):
    return trade(rows, Rules(costs=False, **rule))["trades"].iloc[0]


def test_failed_breakout_sells_at_next_open_but_only_early():
    rows = [FLAT, BUY, (1.0, 1.01, 0.97, 0.99), (0.985, 1.0, 0.98, 1.0), (1.0, 1.0, 1.0, 1.0)]
    t = only(rows, fail_days=10)
    assert (t["reason"], t["exit"]) == ("failed breakout", 0.985)
    assert only(rows, fail_days=1)["reason"] == "still open"  # the weak close came on the second session
    assert only(rows)["reason"] == "still open"


def test_failed_breakout_counts_the_day_of_purchase():
    t = only([FLAT, (0.99, 1.02, 0.97, 0.98), (0.975, 0.99, 0.97, 0.98)], fail_days=1)
    assert (t["reason"], t["exit"]) == ("failed breakout", 0.975)


def test_breakeven_stop_waits_for_a_close_and_the_next_session():
    spike = (1.01, 1.12, 0.99, 1.05)  # reached +10% but did not close there
    assert only([FLAT, BUY, spike, (1.0, 1.0, 0.95, 0.96)], breakeven=0.10)["reason"] == "still open"
    strong = (1.02, 1.12, 0.99, 1.11)  # its own low is below the new stop, which must not matter
    t = only([FLAT, BUY, strong, (1.05, 1.06, 0.98, 0.99)], breakeven=0.10)
    assert (t["reason"], t["exit"]) == ("breakeven stop", 1.0)


def halves(rows, rule=Rules(costs=False, half_at_target=True), capital=100_000):
    up = [(p, p * 1.001, p * 0.999, p) for p in [0.98] * 60]
    df = bars(up + rows)
    p = {"day": df.index[59], "symbol": "A", "status": UP["status"], "score": 1, "vcp": True, "entry": 1.0,
         "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0}
    return run("bursa", {"A": df}, pd.DataFrame([p]), {d: UP for d in df.index}, df.index, capital, rule)


def test_half_is_sold_at_target_and_the_rest_under_the_average():
    r = halves([BUY, (1.1, 1.25, 1.1, 1.2), (0.96, 0.97, 0.95, 0.955), (0.96, 0.97, 0.95, 0.96)])
    t = r["trades"].iloc[0]
    assert len(r["trades"]) == 1 and (t["reason"], t["exit"]) == ("below 50-day average", 0.96)
    shares = t["value"] / 1.0
    half = shares / 2 // 100 * 100
    assert t["pnl"] == pytest.approx(half * 0.20 + (shares - half) * -0.04)
    assert r["curve"]["equity"].iloc[-1] - 100_000 == pytest.approx(t["pnl"])


def test_half_rule_ignores_the_average_before_the_target():
    r = halves([BUY, (0.97, 0.98, 0.95, 0.955), (0.96, 0.97, 0.95, 0.96)])
    assert r["trades"].iloc[0]["reason"] == "still open"


def test_one_lot_cannot_be_halved_so_all_is_sold():
    r = halves([BUY, (1.1, 1.25, 1.1, 1.2), (1.2, 1.2, 1.2, 1.2)], capital=800)
    assert r["trades"].iloc[0]["reason"] == "target"


def test_costs_of_both_sales_are_counted():
    rows = [BUY, (1.1, 1.25, 1.1, 1.2), (1.2, 1.21, 1.19, 1.2)]
    r = halves(rows, Rules(half_at_target=True))
    assert r["curve"]["equity"].iloc[-1] - 100_000 == pytest.approx(r["trades"]["pnl"].sum())
    assert r["trades"]["pnl"].sum() < halves(rows)["trades"]["pnl"].sum()


def losing_streak(rule, n=12):
    """Buys at 1.00, stopped at 0.93, again and again."""
    df = bars([FLAT, (0.99, 1.01, 0.92, 0.95)] * n)
    p = pd.DataFrame([{"day": d, "symbol": "A", "status": UP["status"], "score": 1, "vcp": True, "entry": 1.0,
                       "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0} for d in df.index[::2]])
    return run("bursa", {"A": df}, p, {d: UP for d in df.index}, df.index, 100_000, rule)["trades"]


def test_risk_is_cut_only_after_ten_closed_trades_lose():
    normal, cold = losing_streak(Rules(costs=False)), losing_streak(Rules(costs=False, cold_risk=0.005))
    assert len(cold) == 12
    assert list(cold["value"][:10]) == list(normal["value"][:10])
    assert cold["value"].iloc[10] == pytest.approx(normal["value"].iloc[10] / 2, rel=0.02)
    always = losing_streak(Rules(costs=False, risk=0.005))
    assert always["value"].iloc[0] == pytest.approx(normal["value"].iloc[0] / 2, rel=0.02)


def test_shuffle_keeps_every_proposal():
    p = pd.DataFrame({"score": [1, 1, 2], "symbol": list("ABC")})
    assert shuffled(p, 1).sort_index().equals(p)


def test_compare_runs_every_rule_and_pass_needs_both_markets():
    df = bars([FLAT, BUY, (1.1, 1.25, 1.1, 1.2), (1.2, 1.2, 1.2, 1.2)])
    p = pd.DataFrame([{"day": df.index[0], "symbol": "A", "status": UP["status"], "score": 1, "vcp": True,
                       "entry": 1.0, "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0}])
    rep = {"days": df.index, "proposals": p, "statuses": {d: UP for d in df.index}}
    span = (str(df.index[0].date()), str(df.index[-1].date()))
    r = compare("bursa", {"A": df}, rep, 10_000, runs=2, periods={"full": span, "first half": span})
    assert len(r) == 2 * 2 * len(HABITS)
    v = verdicts(r)
    assert CURRENT not in v.index and not v["pass"].any()


def test_pass_mark():
    def rows(gain, fall, market):
        return [{"rule": n, "market": market, "period": q, "cagr": c, "max_dd": d} for q in ("full", "first half", "second half")
                for n, c, d in ((CURRENT, 0.0, -0.30), ("X", gain, fall))]

    def passed(*r):
        return bool(verdicts(pd.DataFrame(sum(r, [])))["pass"].iloc[0])

    assert passed(rows(0.02, -0.31, "bursa"), rows(0.02, -0.31, "us"))
    assert not passed(rows(0.02, -0.31, "bursa"), rows(0.005, -0.31, "us"))
    assert not passed(rows(0.02, -0.31, "bursa"), rows(0.02, -0.33, "us"))
    assert not passed(rows(0.02, -0.31, "bursa"))


def test_overnight_orders_do_not_buy_back_on_the_day_of_sale():
    rows = [FLAT, (0.99, 1.02, 0.97, 0.98), (0.99, 1.02, 0.98, 1.01), (1.0, 1.02, 0.99, 1.01)]
    df = bars(rows)
    p = pd.DataFrame([{"day": d, "symbol": "A", "status": UP["status"], "score": 1, "vcp": True, "entry": 1.0,
                       "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0} for d in df.index])

    def days_bought(**kw):
        r = run("bursa", {"A": df}, p, {d: UP for d in df.index}, df.index, 100_000,
                Rules(costs=False, fail_days=10, **kw))
        return list(r["trades"]["entry_day"])

    assert days_bought() == [df.index[1], df.index[2]]  # sold at the open and bought back the same day
    assert days_bought(overnight=True) == [df.index[1], df.index[3]]


def test_overnight_orders_cannot_spend_todays_sales():
    a = bars([FLAT, BUY, (1.0, 1.01, 0.99, 1.0), (0.95, 0.95, 0.90, 0.92)])
    b = bars([FLAT, FLAT, FLAT, BUY])
    base = {"status": UP["status"], "score": 1, "vcp": True, "entry": 1.0, "target": 1.2, "setup": True, "k": 1.0}
    p = pd.DataFrame([base | {"day": a.index[0], "symbol": "A", "stop": 0.95}, base | {"day": a.index[2], "symbol": "B",
                                                                                     "stop": 0.99}])

    def bought(**kw):
        import tradebot.backtest.engine as e
        rule = Rules(costs=False, risk=1.0, **kw)
        old, e.size_position = e.size_position, lambda entry, stop, eq, lot, hi, r: (int(eq * 0.9 / entry // lot * lot), 1.0)
        try:
            return set(run("bursa", {"A": a, "B": b}, p, {d: UP for d in a.index}, a.index, 100_000, rule)["trades"]["symbol"])
        finally:
            e.size_position = old

    assert bought() == {"A", "B"} and bought(overnight=True) == {"A"}


def test_cold_streak_ignores_trades_closed_today():
    df = bars([FLAT] + [(0.99, 1.01, 0.92, 0.95)] * 12)  # bought and stopped out every day
    p = pd.DataFrame([{"day": d, "symbol": "A", "status": UP["status"], "score": 1, "vcp": True, "entry": 1.0,
                       "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0} for d in df.index])
    t = run("bursa", {"A": df}, p, {d: UP for d in df.index}, df.index, 100_000, Rules(costs=False, cold_risk=0.005))
    v = list(t["trades"]["value"])
    assert v[10] < v[9] * 0.6 and v[9] > v[0] * 0.8
