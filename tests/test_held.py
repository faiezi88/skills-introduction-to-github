import pandas as pd
import pytest
from test_backtest import UP, bars

from tradebot.backtest.engine import Rules, run
from tradebot.backtest.habits import CURRENT
from tradebot.backtest.held import HALF, LIMITS, compare, paired, verdicts

FLAT = (0.98, 0.99, 0.97, 0.98)
BUY = (0.99, 1.02, 0.98, 1.01)
MISS = (0.97, 0.98, 0.96, 0.97)   # never reaches the buy point
STOPPED = (0.95, 0.96, 0.90, 0.91)


def account(stocks, signals, **rule):
    """`stocks`: name -> bars. `signals`: (day number, name), best score first."""
    hist = {s: bars(rows) for s, rows in stocks.items()}
    days = next(iter(hist.values())).index
    p = pd.DataFrame([{"day": days[d], "symbol": s, "status": UP["status"], "score": 100 - n, "vcp": True, "entry": 1.0,
                       "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0} for n, (d, s) in enumerate(signals)])
    return run("bursa", hist, p, {d: UP for d in days}, days, 100_000,
               Rules(costs=False, overnight=True, **rule))


def bought(r):
    return sorted(r["trades"]["symbol"]) if len(r["trades"]) else []


def test_only_the_best_scores_get_a_place():
    stocks = {s: [FLAT, BUY, BUY] for s in "ABCD"}
    signals = [(0, "C"), (0, "A"), (0, "D"), (0, "B")]
    assert bought(account(stocks, signals)) == list("ABCD")
    r = account(stocks, signals, max_held=2)
    assert bought(r) == ["A", "C"]
    assert list(r["curve"]["held"]) == [0, 2, 2]


def test_an_order_that_does_not_fill_still_takes_a_place():
    stocks = {"A": [FLAT, MISS, MISS], "B": [FLAT, BUY, BUY]}
    assert bought(account(stocks, [(0, "A"), (0, "B")], max_held=1)) == []


def test_a_place_is_free_only_after_the_close_of_the_sale():
    stocks = {"A": [FLAT, BUY, STOPPED, FLAT, FLAT], "B": [FLAT, FLAT, BUY, BUY, BUY]}
    assert bought(account(stocks, [(0, "A"), (1, "B")], max_held=1)) == ["A"]  # sold on the day B would be bought
    assert bought(account(stocks, [(0, "A"), (2, "B")], max_held=1)) == ["A", "B"]


def test_invested_limit():
    stocks = {s: [FLAT, BUY, BUY] for s in "ABCDEFGH"}
    signals = [(0, s) for s in "ABCDEFGH"]
    assert account(stocks, signals)["curve"]["invested"].iloc[-1] > 0.5
    half = account(stocks, signals, max_invested=0.5)["curve"]["invested"].iloc[-1]
    assert 0.25 < half <= 0.51


def test_limit_on_stocks_needs_overnight_orders():
    with pytest.raises(ValueError):
        run("bursa", {}, pd.DataFrame(), {}, None, 1, Rules(max_held=3))


def test_compare_runs_every_limit():
    df = bars([FLAT, BUY, (1.1, 1.25, 1.1, 1.2), (1.2, 1.2, 1.2, 1.2)])
    p = pd.DataFrame([{"day": df.index[0], "symbol": s, "status": UP["status"], "score": 1, "vcp": True, "entry": 1.0,
                       "stop": 0.93, "target": 1.2, "setup": True, "k": 1.0} for s in "ABCDEFGHIJ"])
    rep = {"days": df.index, "proposals": p, "statuses": {d: UP for d in df.index}}
    span = (str(df.index[0].date()), str(df.index[-1].date()))
    r = compare("bursa", {s: df for s in "ABCDEFGHIJ"}, rep, 10_000, runs=2, periods={"full": span})
    assert len(r) == 2 * len(LIMITS)
    assert (paired(r).loc[("bursa", "full", CURRENT), ["fall_cut", "gain", "smaller_fall"]] == 0).all()


def test_pass_mark():
    def rows(market, gain, falls, runs=10):
        return [{"rule": n, "market": market, "period": q, "run": i, "cagr": c, "max_dd": d, "win_rate": 0, "invested": 0,
                 "held": 0, "trades": 0} for q in ("full", "first half") for i in range(runs)
                for n, c, d in ((CURRENT, 0.0, -0.30), (HALF, 0.0, -0.10), ("X", gain, -0.30 + falls[i % len(falls)]))]

    def passed(*r):
        v = verdicts(pd.DataFrame(sum(r, [])))
        assert list(v.index) == ["X"]
        return bool(v["pass"].iloc[0])

    good = rows("us", 0.0, [0.05])
    assert passed(rows("bursa", -0.009, [0.05]), good)
    assert not passed(rows("bursa", -0.02, [0.05]), good)          # costs too much return
    assert not passed(rows("bursa", 0.0, [0.02]), good)            # too small a cut
    assert not passed(rows("bursa", 0.0, [0.05] * 6 + [-0.05] * 4), good)  # not in enough runs
    assert not passed(good)                                        # one market only
    worse_half = [r | {"max_dd": -0.4} if r["period"] == "first half" and r["rule"] == "X" else r
                  for r in rows("bursa", 0.0, [0.05])]
    assert not passed(worse_half, good)
