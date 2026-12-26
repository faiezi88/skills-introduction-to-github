"""Paper trading account + trade journal (SQLite).

* mode='paper'  : simulated order with fake money (default)
* mode='manual' : you traded at your real broker (e.g. Bursa) and are logging it here
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..config import DB_PATH, MARKETS, SETTINGS
from ..data.universe import sector_of
from .limits import AccountState, Limits, account_state, check_limits, closes
from .risk import check_order, market_of
from .splits import apply_splits, find_splits, splits as yahoo_splits

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    market TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty REAL NOT NULL,
    price REAL NOT NULL,
    fees REAL NOT NULL DEFAULT 0,
    currency TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'paper',
    stop REAL,
    target REAL,
    setup TEXT,
    note TEXT
);
"""


class OrderRejected(Exception):
    pass


def positions_from(df: pd.DataFrame) -> pd.DataFrame:
    """Positions from a trade list in time order (average cost)."""
    rows = {}
    for _, t in df.iterrows():
        p = rows.setdefault(t["symbol"], {"symbol": t["symbol"], "market": t["market"], "currency": t["currency"],
                                          "qty": 0.0, "cost": 0.0, "realised": 0.0, "stop": None, "target": None,
                                          "check": False})
        if t["side"] == "buy":
            p["qty"] += t["qty"]
            p["cost"] += t["qty"] * t["price"] + t["fees"]
            if pd.notna(t["stop"]):
                p["stop"], p["check"] = t["stop"], bool(t.get("check", False))
            p["target"] = t["target"] if pd.notna(t["target"]) else p["target"]
        else:
            avg = p["cost"] / p["qty"] if p["qty"] else 0
            p["realised"] += t["qty"] * (t["price"] - avg) - t["fees"]
            p["cost"] -= avg * t["qty"]
            p["qty"] -= t["qty"]
    out = pd.DataFrame(rows.values())
    if out.empty:
        return pd.DataFrame(columns=["symbol", "market", "currency", "qty", "avg_cost", "realised", "stop", "target",
                                     "check"])
    out["avg_cost"] = out["cost"] / out["qty"].where(out["qty"] > 0)
    return out.drop(columns="cost")


class PaperAccount:
    def __init__(self, db_path: Path | str | None = None, prices=None, splits=None):
        self.db_path = str(db_path or DB_PATH)
        self.prices = prices or closes  # symbol -> daily closes, used to value the account for the portfolio limits
        self.splits = splits or yahoo_splits
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        return sqlite3.connect(self.db_path)

    # ---------------------------------------------------------------- queries
    def trades(self, mode: str | None = None) -> pd.DataFrame:
        q, args = "SELECT * FROM trades", ()
        if mode:
            q, args = q + " WHERE mode = ?", (mode,)
        with self._conn() as c:
            return pd.read_sql_query(q + " ORDER BY id", c, params=args)

    def cash(self, currency: str, mode: str = "paper") -> float:
        df = self.trades(mode)
        cash = SETTINGS.capital.get(currency, 0.0)
        df = df[df["currency"] == currency]
        for _, t in df.iterrows():
            v = t["qty"] * t["price"]
            cash += (-v - t["fees"]) if t["side"] == "buy" else (v - t["fees"])
        return cash

    def adjusted(self, mode: str | None = None) -> tuple[pd.DataFrame, dict]:
        """Trades in today's share count, and the splits that were applied. The journal keeps what you really traded."""
        t = self.trades(mode)
        t["loggedAt"] = t["stopAt"] = t["ts"]      # written down when placed, and never edited after
        found = find_splits(t, self.prices, self.splits)
        return apply_splits(t, found), found

    def positions(self, mode: str | None = "paper") -> pd.DataFrame:
        """Open positions with average cost (FIFO-free average-cost method) and realised P&L."""
        return positions_from(self.adjusted(mode)[0])

    def held(self, symbol: str, mode: str = "paper") -> float:
        pos = self.positions(mode)
        row = pos[pos["symbol"] == symbol]
        return float(row["qty"].iloc[0]) if len(row) else 0.0

    # ---------------------------------------------------------------- orders
    def state(self, currency: str, mode: str = "paper") -> AccountState:
        trades, found = self.adjusted(mode)
        trades = trades[trades["currency"] == currency]
        state = account_state(trades, currency, SETTINGS.capital.get(currency, 0.0), self.prices,
                              Limits.from_settings(), sector_of)
        for s in sorted(set(trades.loc[trades["id"].astype(str).isin(found), "symbol"])):
            state.notes.append(f"{s}: share split since you bought, limits use the new share count and price")
        return state

    def preview(self, symbol: str, side: str, qty: float, price: float, stop: float | None = None, mode: str = "paper",
                ignore_limits: bool = False):
        """A paper buy over a portfolio limit is refused unless you overrule it. A real trade already happened,
        so it only gets a warning."""
        m = MARKETS[market_of(symbol)]
        cash = self.cash(m.currency, mode) if mode == "paper" else float("inf")
        risk = check_order(symbol, side, qty, price, cash, self.held(symbol, mode), stop)
        over = []
        if side.lower() == "buy" and risk.ok:
            state, sector = self.state(m.currency, mode), sector_of(symbol)
            over = check_limits(state, Limits.from_settings(), sector, qty, price, stop,
                                1e-6 if m.key == "crypto" else m.lot_size)
            if mode == "paper" and not ignore_limits:
                risk.errors += over
                risk.ok = not over
            else:
                risk.warnings += [f"over limit: {o}" for o in over]
            risk.warnings += state.notes + ([] if sector else [f"{symbol}: sector unknown, sector limit not checked"])
        fees = qty * price * m.fee_pct
        return {"symbol": symbol, "side": side, "qty": qty, "price": price, "value": qty * price,
                "fees": fees, "currency": m.currency, "stop": stop, "cash_before": cash,
                "risk_if_stopped": (price - stop) * qty if stop and side == "buy" else None,
                "over_limits": over, "risk": risk}

    def place(self, symbol: str, side: str, qty: float, price: float, stop: float | None = None,
              target: float | None = None, setup: str = "", note: str = "", mode: str = "paper",
              confirmed: bool = False, ignore_limits: bool = False) -> int:
        """Record an order. `confirmed=True` is required: the bot never trades on its own."""
        if not confirmed:
            raise OrderRejected("order not confirmed by user")
        pv = self.preview(symbol, side, qty, price, stop, mode, ignore_limits)
        if not pv["risk"].ok:
            raise OrderRejected("; ".join(pv["risk"].errors))
        if pv["over_limits"]:
            note = f"{note} [over limit: {'; '.join(pv['over_limits'])}]".strip()
        m = MARKETS[market_of(symbol)]
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO trades (ts, market, symbol, side, qty, price, fees, currency, mode, stop, target, setup, note)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (datetime.now().isoformat(timespec="seconds"), m.key, symbol, side.lower(), qty, price,
                 pv["fees"], m.currency, mode, stop, target, setup, note))
            return int(cur.lastrowid)

    def export_csv(self, path: str) -> str:
        self.trades().to_csv(path, index=False)
        return path
