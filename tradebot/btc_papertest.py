"""Forward test with pretend money: the bot's Bitcoin signal beside the 200-day average rule.

Each day's decisions are saved once in STATE/signals.csv and never recalculated, so later knowledge
can't change what was "decided". Fills are worked out from real daily prices with Luno's costs.
No orders are placed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest.bitcoin import BUY, OUT, above_average, load, replay, run, stats

CAPITAL = 10_000


def record(state: Path, df: pd.DataFrame, start: str | None) -> pd.DataFrame:
    """Add decisions for every finished day not yet recorded. Returns all of them."""
    file = Path(state) / "signals.csv"
    old = pd.read_csv(file, index_col="day", parse_dates=["day"]) if file.exists() else None
    if old is None and not start:
        raise SystemExit("first run: pass --start")
    since = old.index[-1] + pd.Timedelta(days=1) if old is not None else pd.Timestamp(start)
    if df.index[-1] < since:
        if old is None:
            raise SystemExit("no finished day since the start day yet")
        return old
    new = replay(df, since)
    new["above_200"] = above_average(df, 200, new.index[0])
    new["close"] = df["Close"]
    file.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(file, mode="a", header=old is None, index_label="day")
    return pd.read_csv(file, index_col="day", parse_dates=["day"])


def accounts(sig: pd.DataFrame, df: pd.DataFrame) -> dict[str, dict]:
    d = df.loc[df.index.intersection(sig.index)]
    sig = sig.loc[d.index]
    up, always = sig["above_200"].astype(bool), pd.Series(True, index=d.index)
    return {
        "Bot signal": run(d, sig["signal"] == BUY, sig["signal"] == OUT, sig["entry"], sig["stop"]),
        "200-day average": run(d, up, ~up),
        "Just holding": run(d, always, ~always),
    }


def report(res: dict[str, dict], df: pd.DataFrame) -> str:
    days = next(iter(res.values()))["curve"].index
    average = df["Close"].rolling(200).mean().loc[days[-1]]
    lines = [f"Bitcoin paper test, {days[0].date()} to {days[-1].date()} (days end 8am Malaysia time). "
             f"Bitcoin RM{df['Close'].loc[days[-1]]:,.0f}, 200-day average RM{average:,.0f}"]
    for name, r in res.items():
        worst = stats(r["curve"])["max_dd"] if len(days) > 1 else 0.0
        value = CAPITAL * r["curve"].iloc[-1]
        lines.append(f"\n{name}: RM{value:,.2f} ({value / CAPITAL - 1:+.1%}), worst fall {worst:.1%}")
        for t in r["trades"].itertuples():
            state = "OPEN" if t.reason == "still open" else f"SOLD {t.exit_day.date()} {t.reason}"
            lines.append(f"  {state}: bought {t.entry_day.date()} at RM{t.entry:,.0f}, now or sold at "
                         f"RM{t.exit:,.0f} ({t.ret:+.1%})")
    return "\n".join(lines)


def update(state: str | Path, start: str | None = None) -> str:
    df = load()
    return report(accounts(record(Path(state), df, start), df), df)
