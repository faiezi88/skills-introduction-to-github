"""Tiny file cache so a Yahoo outage or rate limit doesn't stop the bot."""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path
from typing import Any, Callable

from ..config import CACHE_DIR


def _path(key: str) -> Path:
    h = hashlib.sha1(key.encode()).hexdigest()[:20]
    return CACHE_DIR / f"{h}.pkl"


def cached(key: str, max_age_s: float, fn: Callable[[], Any]) -> Any:
    """Return cached value if fresh; else call fn. If fn fails, fall back to stale cache."""
    p = _path(key)
    stale = None
    if p.exists():
        try:
            ts, val = pickle.loads(p.read_bytes())
            if time.time() - ts < max_age_s:
                return val
            stale = val
        except Exception:
            stale = None
    try:
        val = fn()
    except Exception:
        if stale is not None:
            return stale
        raise
    if val is not None and not getattr(val, "empty", False):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pickle.dumps((time.time(), val)))
    elif stale is not None:
        return stale
    return val
