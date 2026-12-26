"""The tracker app's risk document."""
from datetime import datetime, timezone

import pandas as pd
import pytest

from test_daily import _buy, _state
from tradebot import daily
from tradebot.config import SETTINGS


@pytest.fixture(autouse=True)
def _keep_settings(monkeypatch):
    for k in ("risk_per_trade", "max_open_risk", "max_sector_pct", "pause_drawdown"):
        monkeypatch.setattr(SETTINGS, k, getattr(SETTINGS, k))
    monkeypatch.setattr(SETTINGS, "capital", {"MYR": 10_000.0, "USD": 5_000.0})


NOW = datetime(2026, 1, 9, 12, tzinfo=timezone.utc)


def test_pause_and_peak_per_account():
    s = _state(trades={"1": _buy("1155.KL", 10, qty=500, stop=8.0), "2": _buy("AAPL", 100, mode="manual", qty=10)})
    c = pd.Series([10.0, 12.0, 9.0], index=pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-07"]))
    r = daily.risk_doc(s, lambda x: c if x == "1155.KL" else None, NOW)
    a = r["accounts"]["paper"]["MYR"]
    assert a["peak"] == 11_000 and a["equity"] == 9_500 and a["pausedUntil"] == "2026-02-06"
    assert r["accounts"]["manual"]["MYR"]["pausedUntil"] is None
    assert r["accounts"]["manual"]["USD"]["equity"] == 5_000
    assert r["sectors"] == {"1155.KL": "Financial Services", "AAPL": "Information Technology"}
    assert r["limits"] == {"openRisk": 0.06, "sector": 0.25, "drawdown": 0.10, "pauseDays": 30, "maxStop": 0.08}


def test_trades_count_on_the_malaysian_date():
    late = _buy("1155.KL", 10, qty=500, stop=8.0, at="2026-01-05T17:30:00.000Z")   # 6 January in Malaysia
    c = pd.Series([12.0, 10.0], index=pd.to_datetime(["2026-01-05", "2026-01-06"]))
    assert daily.risk_doc(_state(trades={"1": late}), lambda x: c, NOW)["accounts"]["paper"]["MYR"]["peak"] == 10_000


def test_limits_come_from_the_apps_settings_and_zero_means_off():
    daily.apply_settings(_state(settings={"main": {"openRiskPct": 5, "sectorPct": 30, "pausePct": 0}}))
    assert (SETTINGS.max_open_risk, SETTINGS.max_sector_pct, SETTINGS.pause_drawdown) == (0.05, 0.30, 0.0)


def test_daily_update_carries_the_risk_document_and_proposal_sectors(monkeypatch):
    docs = daily.build_update("bursa", _state(trades={"1": _buy("1155.KL", 10, stop=9.3)}))
    assert set(docs["latest/risk"]["accounts"]) == {"paper", "manual"}
    assert all("sector" in p for p in docs["latest/bursa"]["proposals"])
