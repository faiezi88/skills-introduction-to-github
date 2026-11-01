"""Free news headlines from RSS feeds (Phase 1). AI summary comes in Phase 2."""

from __future__ import annotations

import logging
from datetime import datetime

from ..config import NEWS_FEEDS
from ..data.cache import cached

log = logging.getLogger(__name__)


def fetch_headlines(limit_per_feed: int = 8) -> list[dict]:
    import feedparser

    def fetch():
        items = []
        for source, url in NEWS_FEEDS.items():
            try:
                feed = feedparser.parse(url, agent="Mozilla/5.0 tradebot")
                for e in feed.entries[:limit_per_feed]:
                    ts = e.get("published_parsed") or e.get("updated_parsed")
                    items.append({
                        "source": source, "title": e.get("title", "").strip(), "link": e.get("link", ""),
                        "published": datetime(*ts[:6]) if ts else None,
                    })
            except Exception as ex:  # pragma: no cover - network
                log.warning("feed %s failed: %s", source, ex)
        items.sort(key=lambda x: x["published"] or datetime.min, reverse=True)
        return items

    try:
        return cached("news:headlines", 60 * 30, fetch) or []
    except Exception:
        return []
