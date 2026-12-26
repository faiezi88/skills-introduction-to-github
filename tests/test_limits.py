import pandas as pd
import pytest

from tradebot.data import universe
from tradebot.trading.limits import DrawdownPause, Limits, account_state, check_limits
from tradebot.trading.paper import OrderRejected, PaperAccount

LIM = Limits(open_risk=0.06, sector=0.25, drawdown=0.10, pause_days=30)
SECTORS = {"A": "Tech", "B": "Tech", "C": "Energy"}


def day(n):
    return pd.Timestamp("2026-01-01") + pd.Timedelta(days=n)


def trade(symbol, side, qty, price, stop=None, n=0, currency="USD", fees=0.0):
    return {"ts": day(n).isoformat(), "symbol": symbol, "side": side, "qty": qty, "price": price, "fees": fees,
            "currency": currency, "market": "us", "stop": stop, "target": None}


def state(trades, closes=None, limits=LIM, today=10):
    closes = closes or {}
    return account_state(pd.DataFrame(trades), "USD", 10_000, closes.get, limits, SECTORS.get, day(today))


def series(**by_day):
    return pd.Series({day(int(k[1:])): v for k, v in by_day.items()})


# ---------------------------------------------------------------- the pause
def test_pause_starts_at_the_limit_and_restarts_from_the_new_level():
    p = DrawdownPause(LIM)
    assert [p.update(day(n), e) for n, e in ((0, 100), (1, 120), (2, 109), (3, 108))] == [False, False, False, True]
    assert p.update(day(32), 108) and p.until == day(33)
    assert not p.update(day(33), 100)   # 30 days on: the peak is measured again from 100
    assert not p.update(day(34), 91)
    assert p.update(day(35), 90)


def test_pause_can_be_switched_off():
    p = DrawdownPause(Limits(drawdown=0))
    assert not p.update(day(0), 100) and not p.update(day(1), 10)


# ---------------------------------------------------------------- account state
def test_open_risk_is_the_loss_if_every_stop_is_hit():
    s = state([trade("A", "buy", 10, 100, 93), trade("C", "buy", 10, 50, 46)])
    assert s.open_risk == pytest.approx(70 + 40)


def test_stop_above_cost_counts_as_no_risk():
    assert state([trade("A", "buy", 10, 100, 105)]).open_risk == 0


def test_position_without_a_stop_is_assumed_to_lose_the_maximum_stop():
    s = state([trade("A", "buy", 10, 100)])
    assert s.open_risk == pytest.approx(80) and any("no stop" in n for n in s.notes)


def test_sector_values_use_latest_prices():
    s = state([trade("A", "buy", 10, 100, 93), trade("B", "buy", 10, 50, 46)], {"A": series(d0=100, d9=120)})
    assert s.sectors == {"Tech": pytest.approx(1200 + 500)}
    assert s.equity == pytest.approx(10_200)
    assert any("B" in n and "cost" in n for n in s.notes)   # no price: valued at cost, and says so


def test_only_the_accounts_own_currency_counts():
    s = state([trade("A", "buy", 10, 100, 93, currency="MYR")])
    assert s.open_risk == 0 and s.equity == 10_000


def test_drawdown_comes_from_the_daily_account_value():
    t = [trade("A", "buy", 50, 100, 80)]
    s = state(t, {"A": series(d0=100, d3=140, d5=115)})   # 12,000 then 10,750
    assert s.peak == pytest.approx(12_000) and s.paused_until == day(35)
    assert s.drawdown == pytest.approx(-1250 / 12_000)
    assert state(t, {"A": series(d0=100, d3=140, d5=115)}, today=40).paused_until is None


def test_closed_losses_still_count_after_selling():
    s = state([trade("A", "buy", 50, 100, 80), trade("A", "sell", 50, 75, n=2)], {"A": series(d0=100, d2=75)})
    assert s.equity == pytest.approx(8_750) and s.paused_until == day(32) and s.open_risk == 0


# ---------------------------------------------------------------- checking one buy
def test_total_risk_limit_names_the_largest_buy_that_fits():
    s = state([trade("C", "buy", 100, 20, 15)])   # 500 of the 600 allowed
    out = check_limits(s, LIM, "Tech", 20, 50, 40, lot=1)
    assert len(out) == 1 and "total open risk" in out[0] and "largest buy that fits: 10" in out[0]
    assert check_limits(s, LIM, "Tech", 10, 50, 40, lot=1) == []


def test_sector_limit_rounds_down_to_whole_lots():
    s = state([trade("A", "buy", 10, 100, 95)])   # 1,000 of the 2,500 allowed
    out = check_limits(s, LIM, "Tech", 400, 5, 4.8, lot=100)
    assert "Tech" in out[0] and "largest buy that fits: 300" in out[0]
    assert check_limits(s, LIM, "Energy", 400, 5, 4.8, lot=100) == []


def test_unknown_sector_is_not_capped():
    assert check_limits(state([trade("A", "buy", 1, 100, 95)]), LIM, None, 90, 100, 99, lot=1) == []


def test_zero_switches_a_limit_off():
    s = state([trade("C", "buy", 100, 20, 10)])
    off = Limits(open_risk=0, sector=0, drawdown=0)
    assert check_limits(s, off, "Energy", 100, 50, 40, lot=1) == []


# ---------------------------------------------------------------- orders
@pytest.fixture
def acct(tmp_path, monkeypatch):
    monkeypatch.setattr("tradebot.trading.paper.sector_of", lambda s: {"AAPL": "Tech", "MSFT": "Tech"}.get(s))
    return PaperAccount(tmp_path / "t.db", prices=lambda s: None)


def test_paper_buy_over_a_limit_is_refused_unless_you_overrule_it(acct):
    acct.place("AAPL", "buy", 10, 100, 95, confirmed=True)      # 20% of USD 5,000
    with pytest.raises(OrderRejected, match="Tech"):
        acct.place("MSFT", "buy", 10, 100, 95, confirmed=True)
    acct.place("MSFT", "buy", 10, 100, 95, confirmed=True, ignore_limits=True)
    assert "over limit" in acct.trades()["note"].iloc[-1]


def test_a_real_trade_is_always_recorded_with_a_warning(acct):
    acct.place("AAPL", "buy", 10, 100, 95, mode="manual", confirmed=True)
    pv = acct.preview("MSFT", "buy", 10, 100, 95, mode="manual")
    assert pv["risk"].ok and any("Tech" in w for w in pv["risk"].warnings)


def test_selling_is_never_limited(acct):
    acct.place("AAPL", "buy", 10, 100, 95, confirmed=True)
    acct.place("MSFT", "buy", 10, 100, 95, confirmed=True, ignore_limits=True)
    assert acct.preview("AAPL", "sell", 10, 50)["risk"].ok


def test_unknown_sector_warns(acct):
    assert any("sector" in w for w in acct.preview("ZZZ", "buy", 1, 100, 95)["risk"].warnings)


# ---------------------------------------------------------------- sectors
def test_sector_lookup(tmp_path, monkeypatch):
    (tmp_path / "sectors.csv").write_text("symbol,sector,source\n1155.KL,Financial Services,Yahoo\n")
    monkeypatch.setattr(universe, "UNIVERSE_DIR", tmp_path)
    universe.load_sectors.cache_clear()
    assert universe.sector_of("1155.KL") == "Financial Services"
    assert universe.sector_of("BTC/MYR") == "Bitcoin"
    assert universe.sector_of("ZZZ") is None
    universe.load_sectors.cache_clear()


def test_bitcoin_is_valued_in_ringgit_when_luno_is_down(monkeypatch):
    from tradebot.data import providers
    from tradebot.trading import limits

    idx = pd.date_range("2026-01-05", periods=2)

    def yahoo(self, symbol, period=None):
        return pd.DataFrame({c: [100.0, 110.0] if symbol == "BTC-USD" else [4.0, 4.0]
                             for c in providers.OHLCV}, index=idx)

    def down(self):
        raise RuntimeError("no Luno")

    monkeypatch.setattr(providers.YahooProvider, "history", yahoo)
    monkeypatch.setattr(providers.CryptoProvider, "_ex", down)
    monkeypatch.setattr(limits, "get_provider", lambda m: providers.CryptoProvider("luno"))
    assert list(limits.closes("BTC/MYR")) == [400.0, 440.0]


# ---------------------------------------------------------------- command line
def test_risk_command_shows_each_account(tmp_path, monkeypatch, capsys):
    from tradebot import cli
    from tradebot.trading import paper

    monkeypatch.setattr(paper, "DB_PATH", tmp_path / "c.db")
    monkeypatch.setattr(paper, "sector_of", lambda s: "Tech")
    monkeypatch.setattr(paper, "closes", lambda s: None)
    cli.main(["buy", "AAPL", "10", "--price", "100", "--stop", "95", "-y"])
    with pytest.raises(SystemExit):
        cli.main(["buy", "MSFT", "10", "--price", "100", "--stop", "95", "-y"])
    capsys.readouterr()
    cli.main(["risk"])
    out = capsys.readouterr().out
    assert "USD" in out and "open risk 1.0% of 6%" in out and "Tech" in out
    cli.main(["buy", "MSFT", "10", "--price", "100", "--stop", "95", "-y", "--ignore-limits"])
    assert "recorded trade #2" in capsys.readouterr().out


def test_a_loss_on_the_first_day_counts_from_the_starting_capital():
    s = state([trade("A", "buy", 50, 100, 80)], {"A": series(d0=75)})
    assert s.peak == 10_000 and s.paused_until == day(30)
