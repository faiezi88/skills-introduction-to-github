import json

import numpy as np
import pandas as pd
import pytest
from helpers import frame, uptrend

from tradebot.calm_papertest import EVERY, account, piece, ranking, record_checks, report


def full(df):
    return df.assign(SplitClose=df["Close"], Raw=df["Close"])


def market(n=400, daily=0.001):
    """40 stocks: the first 20 are calm, and among them a higher number rises faster."""
    hist = {}
    for i in range(40):
        rng = np.random.default_rng(i)
        rise, noise = (0.0002 * i, 0.004) if i < 20 else (0.01, 0.03)
        hist[f"S{i:02}"] = full(frame(2 * np.exp(np.cumsum(rng.normal(rise, noise, n))), np.full(n, 5e6)))
    return hist, full(uptrend(n, daily=daily))


def cut(hist, idx, end):
    return {s: d.iloc[:end + 1] for s, d in hist.items()}, idx.iloc[:end + 1]


def go(path, hist, idx, start=300, ends=(399,)):
    for end in ends:
        h, x = cut(hist, idx, end)
        meta, checks = record_checks(path, str(idx.index[start].date()), h, x)
    return meta, checks, account(checks, meta, h, x)


def test_ranking_takes_calm_risers_and_ignores_later_prices():
    hist, idx = market()
    day = idx.index[320]
    t = ranking(hist, idx, day)
    assert all(int(s[1:]) < 20 for s in t["symbol"])
    assert t["rise"].is_monotonic_decreasing and len(t) == 20
    pd.testing.assert_frame_equal(t, ranking(*cut(hist, idx, 320), day))


def test_weekly_runs_equal_one_catch_up_run(tmp_path):
    hist, idx = market()
    meta, checks, a = go(tmp_path / "a", hist, idx, ends=(300, 301, 310, 321, 350, 399))
    meta2, checks2, b = go(tmp_path / "b", hist, idx)
    assert meta == meta2
    assert [idx.index.get_loc(d) for d in meta["checks"]] == list(range(300, 400, EVERY))
    pd.testing.assert_frame_equal(checks, checks2)
    pd.testing.assert_frame_equal(a["curve"], b["curve"])


def test_saved_checks_are_never_rewritten(tmp_path):
    hist, idx = market()
    go(tmp_path, hist, idx, ends=(310,))
    before = (tmp_path / "checks.csv").read_text()
    go(tmp_path, {s: d.assign(Close=d["Close"][::-1].to_numpy()) for s, d in hist.items()}, idx, ends=(320,))
    assert (tmp_path / "checks.csv").read_text() == before


def test_buys_at_next_close_in_lots_and_money_adds_up(tmp_path):
    hist, idx = market()
    meta, checks, r = go(tmp_path, hist, idx)
    t = r["trades"]
    assert t["buy_day"].min() == idx.index[301] and (t["shares"] % 100 == 0).all()
    assert r["cash"] >= 0
    opened = t[t["reason"] == "still open"]
    assert len(opened) <= 10
    assert r["curve"]["equity"].iloc[-1] == pytest.approx(r["cash"] + opened["proceeds"].sum())
    assert r["curve"]["equity"].iloc[-1] == pytest.approx(10_000 + t["pnl"].sum() + r["interest"])


def test_weak_market_means_cash_only(tmp_path):
    hist, idx = market(daily=-0.001)
    meta, checks, r = go(tmp_path, hist, idx, ends=(310,))
    assert r["trades"].empty and not r["buying"]
    assert r["curve"]["equity"].iloc[-1] == pytest.approx(10_000 * (1 + 0.025 / 252) ** 10)
    text = report(r, checks, meta, {})
    assert "cash only" in text and "Next check in 11 trading days" in text


def test_market_turning_weak_sells_everything_at_the_next_close(tmp_path):
    hist, idx = market()
    idx = idx.copy()
    idx.iloc[310:, idx.columns.get_loc("Close")] *= 0.5
    _, _, r = go(tmp_path, hist, idx, ends=(330,))
    assert len(r["trades"]) and (r["trades"]["end_day"] == idx.index[322]).all()


def test_later_dividend_or_split_changes_nothing_already_bought(tmp_path):
    hist, idx = market()
    meta, checks, a = go(tmp_path, hist, idx)
    prices = ["Open", "High", "Low", "Close"]
    later = {s: d.assign(**{c: d[c] * 0.47 for c in [*prices, "SplitClose"]}) for s, d in hist.items()}
    pd.testing.assert_frame_equal(a["curve"], account(checks, meta, later, idx)["curve"])


def test_suspended_stock_waits_and_broken_history_is_closed(tmp_path):
    hist, idx = market()
    meta, checks, r = go(tmp_path, hist, idx)
    s = r["trades"].loc[r["trades"]["reason"] == "still open", "symbol"].iloc[0]
    quiet = dict(hist) | {s: hist[s].assign(Volume=hist[s]["Volume"].where(hist[s].index < idx.index[301], 0))}
    assert s not in set(account(checks, meta, quiet, idx)["trades"]["symbol"])
    broken = dict(hist) | {s: hist[s].iloc[:390], f"{s}#2": hist[s].iloc[390:]}
    assert piece(broken, s, idx.index[395]) == f"{s}#2"
    t = account(checks, meta, broken, idx)["trades"].set_index("symbol")
    assert "check by hand" in t.at[s, "reason"] and t.at[s, "end_day"] == idx.index[390]


def test_first_run_needs_a_start_day(tmp_path):
    hist, idx = market()
    with pytest.raises(SystemExit):
        record_checks(tmp_path, None, hist, idx)
    go(tmp_path, hist, idx, start=399)
    assert json.loads((tmp_path / "meta.json").read_text())["recorded_to"] == str(idx.index[399].date())


def test_sector_rule_takes_calm_leaders_of_the_leading_sectors(tmp_path):
    hist, idx = market()
    sectors = {s: f"sector {int(s[1:]) // 5}" for s in hist}  # 0 to 3 hold the calm stocks, 4 to 7 the wild ones
    prices = {}
    for s, d in hist.items():
        boost = np.linspace(1, 20 if sectors[s] in ("sector 1", "sector 2", "sector 5") else 1, 127)
        prices[s] = d.assign(Close=d["Close"].to_numpy() * np.r_[np.ones(len(d) - 127), boost] / 20)
    hist = {s: d.assign(SplitClose=d["Close"], Raw=d["Close"]) for s, d in prices.items()}
    t = ranking(hist, idx, idx.index[-1], "sector", sectors)
    assert set(t["symbol"].map(sectors)) <= {"sector 1", "sector 2"} and 0 < len(t) <= 10
    meta, checks = record_checks(tmp_path, str(idx.index[-10].date()), hist, idx, "sector", sectors)
    r = account(checks, meta, hist, idx)
    assert 0 < len(r["trades"]) <= 5
    with pytest.raises(SystemExit):
        record_checks(tmp_path, None, hist, idx, "calm")


def test_no_calm_stock_in_a_leading_sector_is_a_saved_check_that_buys_nothing(tmp_path):
    hist, idx = market()
    sectors = {s: "calm" if int(s[1:]) < 20 else f"wild {int(s[1:]) % 3}" for s in hist}
    meta, checks = record_checks(tmp_path, str(idx.index[350].date()), hist, idx, "sector", sectors)
    assert list(checks["symbol"]) == ["none"] * len(meta["checks"])
    assert account(checks, meta, hist, idx)["trades"].empty


def test_bad_downloads_stop_the_run_and_save_nothing(tmp_path):
    hist, idx = market()
    with pytest.raises(SystemExit, match="sectors.csv"):
        record_checks(tmp_path, str(idx.index[300].date()), hist, idx, "sector", {})
    assert not (tmp_path / "meta.json").exists()
    go(tmp_path, hist, idx, ends=(310,))
    with pytest.raises(SystemExit, match="before the last run"):
        go(tmp_path, hist, idx, ends=(305,))


def test_update_refuses_partial_prices(tmp_path, monkeypatch):
    import tradebot.calm_papertest as cp

    hist, idx = market()
    uni = pd.DataFrame({"symbol": list(hist), "name": list(hist)})
    got = dict(hist)
    monkeypatch.setattr(cp, "load_universe", lambda m: uni)
    monkeypatch.setattr(cp, "load", lambda symbols, *a, **k: {symbols[0]: idx} if len(symbols) == 1 else dict(got))
    start = str(idx.index[300].date())
    assert "open" in cp.update(tmp_path, start)
    bought = pd.read_csv(tmp_path / "trades.csv")["symbol"].iloc[0]
    del got[bought]
    with pytest.raises(SystemExit, match=bought):
        cp.update(tmp_path)
    for s in list(got)[:10]:
        del got[s]
    with pytest.raises(SystemExit, match="stocks arrived"):
        cp.update(tmp_path)
