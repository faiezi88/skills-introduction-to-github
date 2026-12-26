import numpy as np
import pandas as pd
import pytest

from tradebot.backtest.bitcoin import replay, run, stats
from tradebot.data import providers
from tradebot.data.providers import CryptoProvider, drop_unfinished, last_close
from tradebot.strategy.proposals import bitcoin_signal_from


def bars(rows, start="2024-01-01"):
    idx = pd.date_range(start, periods=len(rows))
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx, dtype=float).assign(Volume=1e6)


def flat(prices):
    return bars([(p, p, p, p) for p in prices])


def flags(df, *on):
    return pd.Series([i in on for i in range(len(df))], index=df.index)


def walk(n=420, seed=1):
    c = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.003, 0.03, n)))
    return bars(np.c_[c, c * 1.01, c * 0.98, c]).assign(Volume=np.random.default_rng(2).uniform(1, 2, n))


# ------------------------------------------------------------ prices
class FakeYahoo:
    btc = flat([100, 200, 300])                                    # Mon 1, Tue 2, Wed 3 January
    rate = flat([4.0, 5.0]).set_axis(pd.to_datetime(["2023-12-29", "2024-01-02"]))

    def history(self, symbol, period=None):
        return {"BTC-USD": self.btc, "MYR=X": self.rate}[symbol]


@pytest.fixture
def luno_down(monkeypatch):
    def fail(self):
        raise RuntimeError("needs a key")

    monkeypatch.setattr(CryptoProvider, "_ex", fail)
    monkeypatch.setattr(providers, "YahooProvider", FakeYahoo)


def test_fallback_prices_are_ringgit_at_each_days_rate(luno_down):
    df = CryptoProvider("luno").history("BTC/MYR")
    assert df["Close"].tolist() == [400, 1000, 1500]
    assert df["Volume"].tolist() == [1e6] * 3
    assert CryptoProvider("luno").quote("BTC/MYR") == 1500


def test_no_exchange_rate_means_no_price_rather_than_dollars(luno_down, monkeypatch):
    monkeypatch.setattr(FakeYahoo, "rate", FakeYahoo.rate.iloc[:0])
    assert CryptoProvider("luno").history("BTC/MYR").empty
    assert CryptoProvider("luno").quote("BTC/MYR") is None


def test_dollar_pair_is_not_converted(luno_down):
    assert CryptoProvider("kraken").history("BTC/USD")["Close"].tolist() == [100, 200, 300]


def test_bitcoin_day_ends_at_midnight_utc_even_at_weekends():
    sunday = pd.Timestamp("2024-01-07 12:00", tz="UTC")
    assert last_close("BTC-USD", sunday).date() == pd.Timestamp("2024-01-06").date()
    df = flat([1] * 7)
    assert drop_unfinished(df, "BTC-USD", sunday).index[-1] == pd.Timestamp("2024-01-06")


# ------------------------------------------------------------ replay
def test_replay_matches_the_live_signal_and_ignores_the_future():
    df = walk()
    full, cut = replay(df, df.index[300]), replay(df.iloc[:361], df.index[300])
    pd.testing.assert_frame_equal(full.loc[:df.index[360]], cut)
    live = bitcoin_signal_from(df.iloc[:361])
    assert full.loc[df.index[360], ["signal", "entry", "stop"]].tolist() == [live["signal"], live["entry"], live["stop"]]


# ------------------------------------------------------------ trading
def test_switch_rule_trades_at_the_next_open_and_pays_costs_both_ways():
    df = flat([100, 100, 150, 200, 50])
    r = run(df, buy=flags(df, 1), sell=flags(df, 2), cost=0.01)   # buys at 150, sells at 200
    assert r["curve"].iloc[-1] == pytest.approx(200 / 150 / 1.01 * 0.99)
    assert len(r["trades"]) == 1


def test_buy_stop_fills_only_when_reached_and_not_when_it_gaps_away():
    e = lambda df: pd.Series(110.0, index=df.index)
    missed = bars([(100, 101, 99, 100), (100, 109, 99, 105)])
    assert run(missed, flags(missed, 0), flags(missed), entry=e(missed)).get("trades").empty
    gap = bars([(100, 101, 99, 100), (120, 125, 119, 121)])
    assert run(gap, flags(gap, 0), flags(gap), entry=e(gap)).get("trades").empty
    hit = bars([(100, 101, 99, 100), (100, 112, 99, 111)])
    assert run(hit, flags(hit, 0), flags(hit), entry=e(hit), cost=0)["trades"]["entry"].tolist() == [110]


@pytest.mark.parametrize("day, fill", [((105, 106, 85, 95), 90), ((80, 82, 79, 81), 80)])
def test_stop_fills_at_the_stop_or_at_a_lower_open(day, fill):
    df = bars([(100, 100, 100, 100), (100, 100, 100, 100), day])
    r = run(df, flags(df, 0), flags(df), stop=pd.Series(90.0, index=df.index), cost=0)
    assert r["trades"]["exit"].tolist() == [fill]
    assert r["curve"].iloc[-1] == pytest.approx(fill / 100)


def test_acting_late_uses_a_later_open():
    df = flat([100, 110, 120, 130])
    assert run(df, flags(df, 0), flags(df), delay=1, cost=0)["trades"]["entry"].tolist() == [120]


def test_stats():
    c = pd.Series([1.0, 2.0, 1.0, 4.0], index=pd.to_datetime(["2020-01-01", "2020-06-01", "2021-01-01", "2022-01-01"]))
    s = stats(c)
    assert s["cagr"] == pytest.approx(1.0, abs=0.01)
    assert s["max_dd"] == -0.5


def test_backtest_command_prints_every_rule(monkeypatch, capsys):
    from tradebot import cli
    from tradebot.backtest import bitcoin

    df = walk(300)
    monkeypatch.setattr(bitcoin, "load", lambda: df)
    a = cli.build_parser().parse_args(["btc", "--backtest", "--start", str(df.index[250].date())])
    a.fn(a)
    out = capsys.readouterr().out
    assert "Just holding" in out and "Bot signal" in out and "0.70%" in out


# ------------------------------------------------------------ paper test
def test_paper_test_catching_up_equals_stepwise_updates(tmp_path):
    from tradebot.btc_papertest import accounts, record

    df = walk(420)
    start = str(df.index[250].date())
    for end in (251, 252, 300, 420):
        a = record(tmp_path / "a", df.iloc[:end], start)
    b = record(tmp_path / "b", df, start)
    pd.testing.assert_frame_equal(a, b)
    assert len(b) == 170
    ra = accounts(a, df)
    assert sum(len(r["trades"]) for r in ra.values()) >= 3
    assert set(ra) == {"Bot signal", "200-day average", "Just holding"}


def test_paper_test_never_rewrites_a_recorded_day(tmp_path):
    from tradebot.btc_papertest import record

    df = walk(400)
    record(tmp_path, df.iloc[:390], str(df.index[380].date()))
    before = (tmp_path / "signals.csv").read_text()
    halved = df.copy()
    halved[["Open", "High", "Low", "Close"]] *= 0.5
    record(tmp_path, halved.iloc[:390], None)
    assert (tmp_path / "signals.csv").read_text() == before
    record(tmp_path, halved, None)
    assert (tmp_path / "signals.csv").read_text().startswith(before)


def test_paper_test_first_run_needs_a_start_day(tmp_path):
    from tradebot.btc_papertest import record

    with pytest.raises(SystemExit):
        record(tmp_path, walk(300), None)


def test_paper_test_report_shows_money_and_open_position(tmp_path):
    from tradebot.btc_papertest import accounts, record, report

    df = walk(420)
    text = report(accounts(record(tmp_path, df, str(df.index[250].date())), df), df)
    assert "Just holding: RM" in text and "OPEN" in text
