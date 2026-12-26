"""Forward test: two paper accounts follow the Bursa rules automatically from the same start day.

Each session's signals are saved once in STATE/signals.csv and never recalculated, so later knowledge
can't change what was "decided". Fills are then worked out by the backtest engine from real prices.
The person's own trades are not touched: those live in the tracker app.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .backtest.data import load, split_at_errors
from .backtest.engine import Rules, run
from .backtest.signals import market_statuses, replay
from .config import MARKETS
from .data.universe import load_universe

CAPITAL = 10_000
ACCOUNTS = {
    "Current rules": Rules(),
    "Improved rules": Rules(exit="ma50", max_step=0.007),
}
SIGNAL_COLS = ["day", "symbol", "status", "score", "rs", "vcp", "entry", "stop", "target", "close", "setup"]


def record_signals(state: Path, start: str | None, hist: dict, index_df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Add signals for every session not yet recorded. Returns (meta, all signals)."""
    meta_file, sig_file = state / "meta.json", state / "signals.csv"
    if meta_file.exists():
        meta = json.loads(meta_file.read_text())
        old = pd.read_csv(sig_file, parse_dates=["day"], dtype={"symbol": str})
        since = pd.Timestamp(meta["recorded_to"]) + pd.Timedelta(days=1)
    elif start:
        meta, old, since = {"start": start}, pd.DataFrame(columns=SIGNAL_COLS), pd.Timestamp(start)
    else:
        raise SystemExit("first run: pass --start")
    new_days = index_df.index[index_df.index >= since]
    if len(new_days):
        r = replay("bursa", hist, index_df, str(since.date()))
        if len(r["days"]):
            new = r["proposals"].reindex(columns=SIGNAL_COLS)
            sig = pd.concat([old, new[new["setup"].astype(bool)]]) if len(old) else new[new["setup"].astype(bool)]
            meta["recorded_to"] = str(r["days"][-1].date())
            state.mkdir(parents=True, exist_ok=True)
            sig.to_csv(sig_file, index=False)
            meta_file.write_text(json.dumps(meta))
            return meta, sig
    if "recorded_to" not in meta:
        raise SystemExit("no finished session since the start day yet")
    return meta, old


def accounts(signals: pd.DataFrame, meta: dict, hist: dict, index_df: pd.DataFrame) -> dict[str, dict]:
    days = index_df.loc[meta["start"]:meta["recorded_to"]].index
    sig = signals[[s in hist and d in hist[s].index for s, d in zip(signals["symbol"], signals["day"])]].copy()
    # Quoted-to-adjusted factor, refreshed because later dividends and splits change adjusted prices.
    sig["k"] = [hist[s].at[d, "Raw"] / hist[s].at[d, "Close"] for s, d in zip(sig["symbol"], sig["day"])]
    sig["setup"] = True
    statuses = market_statuses(index_df, days)
    return {n: run("bursa", hist, sig, statuses, days, CAPITAL, r) for n, r in ACCOUNTS.items()}


def report(res: dict[str, dict], meta: dict, status: str, names: dict) -> str:
    lines = [f"Paper test, signals from {meta['start']} to the close of {meta['recorded_to']}. KLCI: {status}"]
    for n, r in res.items():
        t, eq = r["trades"], r["curve"]["equity"]
        held = t[t["reason"] == "still open"] if len(t) else t
        done = t[t["reason"] != "still open"] if len(t) else t
        won = int((done["pnl"] > 0).sum()) if len(done) else 0
        lines.append(f"\n{n}: RM{eq.iloc[-1]:,.2f} ({eq.iloc[-1] / CAPITAL - 1:+.1%}), worst fall "
                     f"{r['stats']['max_dd']:.1%}, {len(done)} closed trades ({won} won), {len(held)} open")
        for x in t.itertuples():
            lines.append(f"  {'OPEN' if x.reason == 'still open' else 'SOLD ' + str(x.exit_day.date()) + ' ' + x.reason}"
                         f" {x.symbol} {names.get(x.symbol.split('#')[0], '')}: bought {x.entry_day.date()},"
                         f" RM{x.value:,.0f}, {x.pnl:+,.2f} ({x.ret:+.1%})")
    return "\n".join(lines)


def update(state: str | Path, start: str | None = None) -> str:
    state = Path(state)
    meta_file = state / "meta.json"
    first = json.loads(meta_file.read_text())["start"] if meta_file.exists() else start
    if not first:
        raise SystemExit("first run: pass --start")
    since = (pd.Timestamp(first) - pd.DateOffset(months=25)).date().isoformat()
    index = MARKETS["bursa"].index_symbol
    index_df = load([index], since, fresh=True)[index]
    uni = load_universe("bursa")
    hist = split_at_errors(load(list(uni["symbol"]), since, fresh=True))
    current = sum(d.index[-1] >= index_df.index[-1] for d in hist.values())
    if current < 0.5 * len(uni):
        raise SystemExit(f"only {current} stocks have prices for {index_df.index[-1].date()}; try again later")
    meta, sig = record_signals(state, start, hist, index_df)
    res = accounts(sig, meta, hist, index_df)
    for n, r in res.items():
        r["trades"].to_csv(state / f"{n.lower().replace(' ', '-')}-trades.csv", index=False)
    last = pd.Timestamp(meta["recorded_to"])
    status = market_statuses(index_df, pd.DatetimeIndex([last]))[last]["status"]
    return report(res, meta, status, dict(zip(uni["symbol"], uni["name"])))
