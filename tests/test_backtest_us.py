"""The US side of the backtest: past index members, delisted stocks, costs and filed earnings. No network."""
import numpy as np
import pandas as pd
import pytest
from helpers import frame, uptrend
from test_backtest import UP, full, random_walks
from test_us_sources import Reply, bar, client, company, fact

from tradebot.backtest import us
from tradebot.backtest.engine import Rules, run, us_cost
from tradebot.backtest.signals import replay, rs_table, stock_features


def test_tickers_come_from_the_member_table_not_the_changes_table():
    text = ("intro\n{| class=wikitable\n! Symbol\n|-\n|{{NyseSymbol|MMM}}\n|[[3M]]\n|-\n| {{NasdaqSymbol|AAPL}} || Apple"
            "\n|-\n|{{NyseSymbol|BRK.B}}\n|Berkshire\n|}\n{| class=wikitable\n|-\n|{{NyseSymbol|GONE}}\n|}")
    assert us.tickers(text) == {"MMM", "AAPL", "BRK-B"}


def test_membership_covers_only_the_time_on_the_list(tmp_path, monkeypatch):
    q = pd.to_datetime(["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01"])
    rows = pd.DataFrame([(q[0], "A"), (q[1], "A"), (q[3], "A"), (q[2], "B"), (q[3], "B")], columns=["day", "symbol"])
    monkeypatch.setattr(us, "HISTORY", tmp_path / "h.csv")
    us.spans(rows, q).to_csv(us.HISTORY, index=False)
    days = pd.to_datetime(["2020-03-31", "2020-06-30", "2020-07-01", "2020-10-01", "2026-01-01"])
    t = us.member_table(us.load_history(), days)
    assert list(t["A"]) == [True, True, False, True, True]
    assert list(t["B"]) == [False, False, True, True, True]


def test_stocks_off_the_list_are_neither_ranked_nor_proposed():
    hist = random_walks()
    feats = {s: stock_features(d) for s, d in hist.items()}
    days = next(iter(hist.values())).index
    members = pd.DataFrame(True, index=days, columns=list(hist))
    members.loc["2025-01-01":, "S0"] = False
    table = rs_table(feats, members)
    assert table["S0"].loc["2025-01-01":].isna().all() and table["S0"].loc[:"2024-12-31"].notna().any()
    without = rs_table({s: f for s, f in feats.items() if s != "S0"})
    assert table.drop(columns="S0").loc["2025-01-01":].equals(without.loc["2025-01-01":])
    r = replay("bursa", hist, full(uptrend(330)), "2025-01-01", workers=1, members=members)["proposals"]
    assert len(r) and "S0" not in set(r["symbol"])


def test_alpaca_columns_match_the_quoted_price_and_value():
    idx = pd.date_range("2024-01-01", periods=2)
    raw = frame([100.0, 25.0], [10, 40]).set_axis(idx)       # 4-for-1 split between the two days
    adj = frame([24.0, 25.0], [40, 40]).set_axis(idx)        # also adjusted for a dividend
    d = us.combine(adj, raw)
    assert list(d["Raw"]) == [100.0, 25.0] and list(d["Close"]) == [24.0, 25.0]
    assert list(d["SplitClose"] * d["Volume"]) == [1000.0, 1000.0]


def test_delisted_symbols_are_looked_up_on_a_day_they_existed(monkeypatch):
    c, calls = client(lambda p: Reply(200, {"bars": {s: [bar("2020-01-03", 10)] for s in p["symbols"].split(",")}}))
    monkeypatch.setattr("tradebot.data.alpaca.get_alpaca", lambda: c)
    monkeypatch.setattr(us, "cached", lambda key, age, fetch: fetch())
    h = pd.DataFrame({"symbol": ["LIVE", "DEAD"], "since": pd.Timestamp("2019-01-01"),
                      "until": [pd.NaT, pd.Timestamp("2021-04-01")]})
    assert set(us.load(h)) == {"LIVE", "DEAD"}
    assert {(p["symbols"], p.get("asof")) for p in calls} == {("LIVE", None), ("DEAD", "2020-12-30")}
    assert {p["adjustment"] for p in calls} == {"all", "raw"}


def test_us_costs():
    assert us_cost(1_000, 10) == pytest.approx((0.30 + 0.99) * 1.08 + 0.03 + 5 / 4.2)  # RM4,200: RM5 stamp duty
    assert us_cost(1_000, 10, sell=True) == pytest.approx(us_cost(1_000, 10) + 0.03)
    assert us_cost(1_000 / 4.2, 1) == pytest.approx((0.3 / 4.2 + 0.99) * 1.08 + 0.003 + 1 / 4.2)  # RM1,000: just RM1
    assert us_cost(1_000_000, 0) == pytest.approx(300.99 * 1.08 + 1_000 / 4.2)                    # capped at RM1,000


def test_us_trade_uses_single_shares_and_percentage_slippage():
    idx = pd.bdate_range("2024-01-01", periods=3)
    df = full(pd.DataFrame([(98, 99, 97, 98), (99, 102, 98, 101), (110, 125, 110, 120)], index=idx,
                           columns=["Open", "High", "Low", "Close"]).assign(Volume=1e6))
    p = pd.DataFrame([{"day": idx[0], "symbol": "A", "status": UP["status"], "score": 1, "rs": 90, "vcp": True,
                       "entry": 100.0, "stop": 92.0, "target": 120.0, "close": 98, "setup": True, "k": 1.0}])
    r = run("us", {"A": df}, p, {d: UP for d in idx}, idx, 5_000, Rules())
    t = r["trades"].iloc[0]
    shares = 6  # 1% of 5,000 at risk, 8 a share
    assert t["entry"] == pytest.approx(100.05)
    assert t["value"] == pytest.approx(shares * 100.05 + us_cost(shares * 100.05, shares))
    assert t["pnl"] == pytest.approx(shares * 120 - us_cost(shares * 120, shares, sell=True) - t["value"])


def test_earnings_count_only_after_they_were_filed():
    hist = {"S0": random_walks()["S0"], "S1": random_walks()["S1"]}
    quarters = [fact("2023-10-01", "2023-12-31", 1.0, "2024-02-01"),
                fact("2024-10-01", "2024-12-31", 2.0, "2025-01-15")]
    facts = {s: company(quarters, quarters) for s in hist}
    idx = full(uptrend(330))
    kw = dict(workers=1)
    base = replay("bursa", hist, idx, "2025-01-01", **kw)["proposals"].set_index(["day", "symbol"])["score"]
    got = replay("bursa", hist, idx, "2025-01-01", facts=facts, **kw)["proposals"].set_index(["day", "symbol"])["score"]
    day = got.index.get_level_values("day")
    changed = (got - base).abs() > 0.05
    assert changed.any() and not changed[day <= "2025-01-15"].any()


def test_one_day_spikes_and_impossible_lows_are_removed():
    df = frame([20.0, 20.2, 26.0, 20.1, 20.3])
    df.iloc[3, df.columns.get_loc("Low")] = 5.0
    d = us.combine(df, df)
    assert list(d["Close"]) == [20.0, 20.2, 20.1, 20.3]
    assert d["Low"].min() > 19
    crash = frame([20.0, 20.2, 12.0, 12.1, 12.3])
    assert len(us.combine(crash, crash)) == 5  # a real fall stays


def test_price_fix_joins_a_spin_off_gap_and_changes_nothing_later(tmp_path, monkeypatch):
    d = full(frame([100.0, 102.0, 60.0, 61.0]))
    (tmp_path / "f.csv").write_text(f"symbol,day,reason\nA,{d.index[2].date()},spin-off\nGONE,2020-01-01,x\n")
    monkeypatch.setattr(us, "FIXES", tmp_path / "f.csv")
    got = us.fix({"A": d})["A"]
    assert got["Close"].iloc[1] == pytest.approx(got["Open"].iloc[2])
    assert got["Close"].iloc[1] / got["Close"].iloc[0] == pytest.approx(1.02)
    assert got.iloc[2:].equals(d.iloc[2:]) and got["Raw"].equals(d["Raw"])
