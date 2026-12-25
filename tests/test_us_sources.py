"""Alpaca price check and SEC earnings. HTTP is faked at the boundary; no network."""
import pandas as pd
import pytest
from helpers import uptrend

from tradebot.data import alpaca, sec


class Reply:
    def __init__(self, status, body=None):
        self.status_code, self.body, self.headers, self.text = status, body or {}, {}, str(body)

    def json(self):
        return self.body


def bar(day, close, volume=100):
    return {"t": f"{day}T05:00:00Z", "o": close, "h": close, "l": close, "c": close, "v": volume}


def client(handler):
    calls = []

    def get(url, params=None, headers=None, timeout=None):
        calls.append(dict(params))
        return handler(params)

    c = alpaca.AlpacaClient("id", "secret", get=get, sleep=lambda s: None)
    return c, calls


# ------------------------------------------------------------------ Alpaca
def test_bars_follow_pages_and_keep_yahoo_symbols():
    def handler(p):
        if "page_token" not in p:
            return Reply(200, {"bars": {"AAPL": [bar("2024-01-03", 10)]}, "next_page_token": "x"})
        return Reply(200, {"bars": {"AAPL": [bar("2024-01-04", 11)], "BRK.B": [bar("2024-01-04", 400)]},
                           "next_page_token": None})

    c, calls = client(handler)
    out = c.bars(["AAPL", "BRK-B"], "2024-01-01")
    assert calls[0]["symbols"] == "AAPL,BRK.B" and calls[0]["adjustment"] == "all"
    assert list(out["AAPL"]["Close"]) == [10, 11]
    assert out["AAPL"].index[0] == pd.Timestamp("2024-01-03")
    assert list(out["BRK-B"]["Close"]) == [400]


def test_paper_only_account_falls_back_to_iex():
    c, _ = client(lambda p: Reply(403) if p["feed"] == "sip" else Reply(200, {"bars": {"AAPL": [bar("2024-01-03", 10)]}}))
    assert "AAPL" in c.bars(["AAPL"], "2024-01-01")
    assert c.feed == "iex"


def test_one_bad_symbol_does_not_lose_the_others():
    def handler(p):
        syms = p["symbols"].split(",")
        return Reply(400) if "BAD" in syms else Reply(200, {"bars": {s: [bar("2024-01-03", 10)] for s in syms}})

    c, _ = client(handler)
    assert set(c.bars(["A", "BAD", "B", "C"], "2024-01-01")) == {"A", "B", "C"}


def test_rate_limit_is_retried():
    replies = [Reply(429), Reply(200, {"bars": {"A": [bar("2024-01-03", 10)]}})]
    c, _ = client(lambda p: replies.pop(0))
    assert "A" in c.bars(["A"], "2024-01-01")


def test_rejected_keys_give_a_clear_error():
    c, _ = client(lambda p: Reply(401))
    with pytest.raises(alpaca.AlpacaError, match="keys"):
        c.bars(["A"], "2024-01-01")


def test_compare_agrees_on_same_prices():
    df = uptrend()
    r = alpaca.compare(df, df * 1.002)
    assert r["ok"] and r["bad_days"] == []


def test_compare_finds_one_wrong_bar():
    good, bad = uptrend(), uptrend()
    day = bad.index[-30]
    bad.loc[day, "Close"] *= 1.4
    r = alpaca.compare(bad, good)
    assert not r["ok"] and day in r["bad_days"]


def test_compare_finds_wrong_latest_price():
    good, bad = uptrend(), uptrend()
    bad["Close"] *= 1.05
    assert not alpaca.compare(bad, good)["ok"]


def test_compare_says_unknown_without_overlap():
    assert alpaca.compare(uptrend(), uptrend().iloc[:0])["ok"] is None


# ------------------------------------------------------------------ SEC
def fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "accn": filed}


def company(eps, net, shares=()):
    units = {"EarningsPerShareDiluted": {"units": {"USD/shares": list(eps)}},
             "NetIncomeLoss": {"units": {"USD": list(net)}},
             "WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": list(shares)}}}
    return sec.rows({"facts": {"us-gaap": units}})


def test_later_filing_replaces_pre_split_value():
    r = company([fact("2023-01-01", "2023-03-31", 4.0, "2023-05-01"),
                 fact("2023-01-01", "2023-03-31", 1.0, "2024-05-01"),
                 fact("2024-01-01", "2024-03-31", 1.5, "2024-05-01")], [])
    assert list(sec.earnings(r)["q_eps"]) == [1.0, 1.5]


def test_as_of_hides_reports_not_yet_filed():
    r = company([fact("2023-01-01", "2023-03-31", 4.0, "2023-05-01"),
                 fact("2024-01-01", "2024-03-31", 1.5, "2024-05-01")], [])
    assert list(sec.earnings(r, as_of="2024-05-01")["q_eps"]) == [4.0]   # filed that day: usable from the next
    assert list(sec.earnings(r, as_of="2024-05-02")["q_eps"]) == [4.0, 1.5]


def test_fourth_quarter_is_worked_out_from_the_annual_report():
    r = company([fact("2023-01-01", "2023-12-31", 10.0, "2024-02-01", "10-K")],
                [fact("2023-01-01", "2023-09-30", 600, "2023-11-01"),
                 fact("2023-01-01", "2023-12-31", 1000, "2024-02-01", "10-K")],
                [fact("2023-01-01", "2023-12-31", 100, "2024-02-01", "10-K")])
    e = sec.earnings(r)
    assert e["q_net"][pd.Timestamp("2023-12-31")] == 400
    assert e["q_eps"][pd.Timestamp("2023-12-31")] == 4.0


def test_annual_eps_comes_from_one_filing_so_splits_cannot_mix():
    old = [fact(f"{y}-01-01", f"{y}-12-31", 40.0, "2023-02-01", "10-K") for y in (2020, 2021, 2022)]
    new = [fact(f"{y}-01-01", f"{y}-12-31", v, "2024-02-01", "10-K") for y, v in ((2021, 1), (2022, 2), (2023, 3))]
    assert list(sec.earnings(company(old + new, []))["a_eps"]) == [1, 2, 3]


def test_merge_keeps_yahoo_when_it_has_a_newer_quarter():
    s = lambda *d: pd.Series([1.0] * len(d), index=pd.to_datetime(list(d)))
    yahoo = {"q_eps": s("2024-03-31", "2024-06-30"), "sector": "Tech"}
    assert sec.merge(yahoo, {"q_eps": s("2024-03-31")})["q_eps"] is yahoo["q_eps"]
    newer = s("2023-06-30", "2024-06-30")
    out = sec.merge(yahoo, {"q_eps": newer})
    assert out["q_eps"] is newer and out["sector"] == "Tech" and "SEC" in out["eps_source"]


def test_sec_is_never_contacted_without_a_contact(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")

    assert sec.SecClient("", get=boom).earnings("AAPL") is None


def test_sec_client_looks_up_company_and_declares_contact():
    seen = []

    def get(url, headers=None, timeout=None):
        seen.append((url, headers["User-Agent"]))
        if "company_tickers" in url:
            return Reply(200, {"0": {"cik_str": 320193, "ticker": "AAPL"}})
        return Reply(200, {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
            fact("2024-01-01", "2024-03-31", 5, "2024-05-01")]}}}}})

    c = sec.SecClient("me@example.com", get=get)
    assert list(c.earnings("AAPL")["q_net"]) == [5]
    assert seen[1][0].endswith("CIK0000320193.json") and "me@example.com" in seen[1][1]
    assert c.earnings("NOPE") is None


# ------------------------------------------------------------------ scan
def test_scan_notes_a_price_mismatch_without_changing_the_action(monkeypatch):
    from tradebot.strategy import proposals

    base, _ = proposals.scan("us", min_tt=0)
    sym = base["symbol"].iloc[0]

    class Fake:
        feed = "sip"

        def bars(self, symbols, start):
            from tradebot.data.providers import synthetic_history
            return {s: synthetic_history(s) * (1.1 if s == sym else 1) for s in symbols}

    monkeypatch.setattr(proposals, "get_alpaca", lambda: Fake())
    df, m = proposals.scan("us", min_tt=0)
    row = df.set_index("symbol")
    assert row.loc[sym, "price_check"].startswith("differs") and "Alpaca" in row.loc[sym, "reasons"]
    assert (row["price_check"] == "ok").sum() == len(df) - 1
    assert row.loc[sym, "action"] == base.set_index("symbol").loc[sym, "action"]
    assert "Alpaca" in m["price_source"]


def test_scan_still_works_when_alpaca_fails(monkeypatch):
    from tradebot.strategy import proposals

    class Down:
        feed = "sip"

        def bars(self, *a):
            raise alpaca.AlpacaError("down")

    monkeypatch.setattr(proposals, "get_alpaca", lambda: Down())
    df, m = proposals.scan("us", min_tt=0)
    assert len(df) and "failed" in m["price_source"]


def test_demo_scan_is_labelled_as_demo_data():
    from tradebot.strategy import proposals

    assert "demo" in proposals.scan("us", min_tt=0)[1]["price_source"].lower()


def test_scan_command_prints_price_warnings(monkeypatch, capsys):
    from tradebot import cli
    from tradebot.strategy import proposals

    monkeypatch.setattr(proposals, "check_prices",
                        lambda h: ({s: "differs: latest close +9.0%" for s in h}, "summary"))
    cli.main(["scan", "us"])
    assert "latest close +9.0%" in capsys.readouterr().out


def test_history_continues_when_a_company_switches_eps_tag():
    old = {"units": {"USD/shares": [fact("2023-01-01", "2023-03-31", 1.0, "2023-05-01")]}}
    new = {"units": {"USD/shares": [fact("2024-01-01", "2024-03-31", 1.5, "2024-05-01")]}}
    r = sec.rows({"facts": {"us-gaap": {"EarningsPerShareDiluted": old, "EarningsPerShareBasicAndDiluted": new}}})
    assert list(sec.earnings(r)["q_eps"]) == [1.0, 1.5]


def test_eps_that_stopped_years_ago_is_dropped():
    r = company([fact("2013-01-01", "2013-03-31", 1.0, "2013-05-01")],
                [fact("2024-01-01", "2024-03-31", 5, "2024-05-01")])
    e = sec.earnings(r)
    assert e["q_eps"] is None and list(e["q_net"]) == [5]


def test_annual_profit_does_not_replace_yahoos_annual_eps():
    net = [fact(f"{y}-01-01", f"{y}-12-31", 1e9, f"{y + 1}-02-01", "10-K") for y in (2021, 2022, 2023)]
    e = sec.earnings(company([], net))
    eps = pd.Series([1.0, 2, 3], index=pd.to_datetime(["2021-12-31", "2022-12-31", "2023-12-31"]))
    assert sec.merge({"a_eps": eps}, e)["a_eps"] is eps
    assert list(sec.merge({}, e)["a_eps"]) == [1e9] * 3
