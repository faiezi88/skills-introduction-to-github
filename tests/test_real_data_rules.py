"""Rules learned from running against real Bursa data."""

import pandas as pd
import pytest
from helpers import uptrend

from tradebot.analysis.canslim import _yoy
from tradebot.data.providers import drop_unfinished, last_close
from tradebot.data.shariah import official_total, parse_text
from tradebot.data.universe import shariah_status


def ts(s):
    return pd.Timestamp(s, tz="Asia/Kuala_Lumpur").tz_convert("UTC")


def test_last_close_during_session_after_close_and_weekend():
    assert last_close("1155.KL", ts("2026-12-24 15:30")).date().isoformat() == "2026-12-23"
    assert last_close("1155.KL", ts("2026-12-24 18:00")).date().isoformat() == "2026-12-24"
    assert last_close("1155.KL", ts("2026-12-27 12:00")).date().isoformat() == "2026-12-25"


def test_unfinished_bar_dropped_only_while_open():
    df = uptrend(5)
    df.index = pd.to_datetime(["2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24"])
    assert len(drop_unfinished(df, "1155.KL", ts("2026-12-24 15:30"))) == 4
    assert len(drop_unfinished(df, "1155.KL", ts("2026-12-24 18:00"))) == 5


def test_yoy_matches_same_quarter_despite_gap():
    s = pd.Series([1.0, 9.0, 9.0, 1.5], index=pd.to_datetime(["2025-09-30", "2025-12-31", "2026-03-31", "2026-09-30"]))
    assert _yoy(s) == pytest.approx(0.5)
    assert _yoy(s.iloc[1:]) is None  # year-ago quarter missing


def test_shariah_parse_skips_change_tables_and_separates_trust():
    text = ("1. 9999 Reclassified Bhd\nTotal\nJumlah 2 3 67%\nLIST OF SHARIAH-COMPLIANT SECURITIES – NOVEMBER 2026\n"
            "1. 5347 Tenaga Nasional Bhd\n2. 03011 Amlex Holdings Bhd\nIslamic business trust\n1. 5320 Prolintas\n")
    assert parse_text(text) == (["5347", "03011"], ["5320"], "NOVEMBER 2026")
    assert official_total(text) == 2


def test_shariah_status_defaults(monkeypatch):
    monkeypatch.setattr("tradebot.data.universe.load_shariah", lambda: {"5347.KL": "yes"})
    df = pd.DataFrame({"symbol": ["5347.KL", "1155.KL", "5235SS.KL"], "name": ["Tenaga", "Maybank", "KLCC"]})
    assert list(shariah_status(df)) == ["yes", "no", "?"]


@pytest.mark.parametrize("price,up,want", [(0.6807, True, 0.685), (1.6516, True, 1.66), (1.5721, False, 1.57),
                                           (12.05, True, 12.06), (2.70, True, 2.70)])
def test_bursa_price_steps(price, up, want):
    from tradebot.strategy.proposals import round_tick

    assert round_tick(price, "bursa", up) == pytest.approx(want)


def test_annual_growth_fails_when_latest_year_fell():
    from tradebot.analysis.canslim import canslim

    a = pd.Series([1.0, 4.0, 3.0], index=pd.date_range("2023-12-31", periods=3, freq="YE"))
    assert canslim(uptrend(), {"a_eps": a}, 90, None)["letters"]["A"] is False
