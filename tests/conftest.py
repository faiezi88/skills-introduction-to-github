import os
import sys
from pathlib import Path

os.environ["TRADEBOT_DEMO"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    from tradebot import config
    from tradebot.data import cache

    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "SETTINGS", config.SETTINGS)
    yield
