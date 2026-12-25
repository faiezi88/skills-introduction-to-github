"""Command line interface.

  python -m tradebot market                 # market direction + world situation + headlines
  python -m tradebot scan bursa             # Minervini / O'Neil proposals for Bursa
  python -m tradebot scan us --min-tt 7     # include "almost" Stage-2 stocks
  python -m tradebot btc                    # Bitcoin signal
  python -m tradebot price 1155.KL
  python -m tradebot check-us               # compare all US prices: Yahoo vs Alpaca
  python -m tradebot earnings AAPL          # official quarterly earnings (SEC)
  python -m tradebot buy AAPL 10 --price 230 --stop 213
  python -m tradebot sell AAPL 10 --price 250
  python -m tradebot log buy 1155.KL 100 --price 9.80 --stop 9.10   # record a real Bursa trade
  python -m tradebot portfolio
  python -m tradebot history
  python -m tradebot backtest --start 2016-01-01   # would the Bursa rules have made money?
  python -m tradebot backtest us            # the same for US stocks, from 2017 (needs the Alpaca key)
  python -m tradebot papertest --state DIR   # current and improved Bursa rules, side by side
  python -m tradebot universe --update      # refresh Bursa + S&P 1500 lists
  python -m tradebot universe --history     # rebuild the past S&P 1500 lists for the US backtest
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def _price(symbol: str) -> float | None:
    from .data.providers import get_provider
    from .trading.risk import market_of

    m = market_of(symbol)
    return get_provider(m).quote(symbol)


def cmd_market(a):
    from .news.headlines import fetch_headlines
    from .strategy.proposals import market_overview

    ov = market_overview()
    print("\n== MARKET DIRECTION ==")
    for k, m in ov["markets"].items():
        if not m.get("status"):
            print(f"  {m['name']}: {m.get('note')}")
            continue
        lo, hi = m["exposure"]
        print(f"  {m['name']:<32} {m['status']:<24} dist.days={m['distribution_days']} "
              f"1m={m['chg_1m']:+.1%} off-high={m['pct_off_high']:+.1%}  exposure {lo:.0%}-{hi:.0%}")
    print("\n== WORLD SITUATION ==")
    for w in ov["world"]:
        print(f"  {w['label']:<20} {w['last']:>10.2f} 1m={w['chg_1m']:+.1%}  {w['note']}")
    if not a.no_news:
        print("\n== HEADLINES ==")
        for h in fetch_headlines()[:15]:
            print(f"  [{h['source']}] {h['title']}")


def cmd_scan(a):
    from .config import MARKETS
    from .strategy.proposals import scan

    def prog(p, msg):
        print(f"  [{p:4.0%}] {msg}", file=sys.stderr)

    df, m = scan(a.market, min_tt=a.min_tt, progress=prog)
    print(f"\nData as of close: {m.get('as_of', '?')}")
    print(f"Market: {m.get('status')} - {m.get('advice', '')}")
    if a.market == "us":
        print(f"Prices: {m['price_source']}")
    print(f"Universe {m['universe']} | with history {m['with_history']} | liquid {m['liquid']} | proposals {len(df)}\n")
    if df.empty:
        print("No stocks pass the Trend Template right now.")
        return
    cols = ["symbol", "name", "action", "styles", "score", "rs", "close", "entry", "stop", "stop_pct",
            "shares", "canslim", "shariah"]
    show = df[cols].head(a.top).copy()
    show["stop_pct"] = (show["stop_pct"] * 100).round(1)
    show["name"] = show["name"].str.slice(0, 22)
    print(show.to_string(index=False))
    for _, r in df[df["price_check"].str.startswith("differs")].iterrows():
        print(f"  ! check the price of {r['symbol']}: Yahoo vs Alpaca {r['price_check']}")
    if MARKETS[a.market].buy_warning and (df["action"] == "BUY SETUP").any():
        print(f"\n! Buy setups: {MARKETS[a.market].buy_warning}")
    print("\nCAN SLIM letters: UPPER=pass, lower=fail, ·=no data. shariah: yes/no/? (remark only)")
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f"saved {a.csv}")


def cmd_btc(a):
    from .strategy.proposals import bitcoin_signal

    s = bitcoin_signal()
    print(f"BTC: {s['signal']}")
    for r in s["reasons"]:
        print("  -", r)
    if "entry" in s:
        print(f"  close {s['close']:,.2f} | pivot {s['entry']:,.2f} | stop {s['stop']:,.2f}")


def cmd_price(a):
    p = _price(a.symbol)
    print(f"{a.symbol}: {p:,.4f}" if p else f"{a.symbol}: no data")


def cmd_check_us(a):
    from .data.alpaca import get_alpaca
    from .data.providers import get_provider
    from .data.universe import load_universe
    from .strategy.proposals import check_prices

    if get_alpaca() is None:
        sys.exit("Alpaca is not set up: put ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY in .env")
    symbols = [s.upper() for s in a.symbols] or list(load_universe("us")["symbol"])
    verdicts, summary = check_prices(get_provider().bulk_history(symbols))
    for s, v in sorted(verdicts.items()):
        if v != "ok":
            print(f"  {s:<8} {v}")
    print(summary)


def cmd_earnings(a):
    from .config import SETTINGS
    from .data.sec import SecClient

    if not SETTINGS.sec_contact:
        sys.exit("SEC data is not set up: put a contact email in SEC_CONTACT in .env")
    e = SecClient(SETTINGS.sec_contact).earnings(a.symbol, a.as_of)
    if not e:
        sys.exit(f"{a.symbol}: no SEC reports found")
    print(f"{a.symbol.upper()} from SEC reports" + (f" filed before {a.as_of}" if a.as_of else ""))
    for key, label in (("q_eps", "Quarterly EPS"), ("q_net", "Quarterly net income"), ("a_eps", "Annual EPS")):
        if e[key] is not None:
            print(f"\n{label}\n{e[key].tail(8).to_string()}")


def _order(a, side: str, mode: str):
    from .trading.paper import OrderRejected, PaperAccount

    acct = PaperAccount()
    price = a.price or _price(a.symbol)
    if not price:
        sys.exit("no price available - pass --price")
    pv = acct.preview(a.symbol, side, a.qty, price, a.stop, mode)
    print(f"\n  {mode.upper()} {side.upper()} {a.qty:g} {a.symbol} @ {price:,.4f} {pv['currency']}")
    print(f"  value {pv['value']:,.2f}  fees {pv['fees']:,.2f}  stop {a.stop or '-'}  target {a.target or '-'}")
    if pv["risk_if_stopped"]:
        print(f"  risk if stopped: {pv['risk_if_stopped']:,.2f} {pv['currency']}")
    for w in pv["risk"].warnings:
        print(f"  ! {w}")
    for e in pv["risk"].errors:
        print(f"  x {e}")
    if not pv["risk"].ok:
        sys.exit(1)
    if not a.yes and input("  Confirm? [y/N] ").strip().lower() != "y":
        print("  cancelled")
        return
    try:
        tid = acct.place(a.symbol, side, a.qty, price, a.stop, a.target, note=a.note or "", mode=mode, confirmed=True)
        print(f"  recorded trade #{tid}")
    except OrderRejected as e:
        sys.exit(f"  rejected: {e}")


def cmd_portfolio(a):
    from .config import SETTINGS
    from .trading.paper import PaperAccount

    acct = PaperAccount()
    for mode in ("paper", "manual"):
        pos = acct.positions(mode)
        pos = pos[pos["qty"] > 0]
        if mode == "paper":
            print("\n== PAPER CASH ==")
            for cur in SETTINGS.capital:
                print(f"  {cur}: {acct.cash(cur):,.2f}")
        print(f"\n== {mode.upper()} POSITIONS ==")
        if pos.empty:
            print("  (none)")
            continue
        pos = pos.copy()
        pos["last"] = [_price(s) for s in pos["symbol"]]
        pos["pnl"] = (pos["last"] - pos["avg_cost"]) * pos["qty"]
        pos["pnl_pct"] = (pos["last"] / pos["avg_cost"] - 1) * 100
        print(pos[["symbol", "currency", "qty", "avg_cost", "last", "pnl", "pnl_pct", "stop", "target"]].round(2).to_string(index=False))
        for _, r in pos.iterrows():
            if r["stop"] and r["last"] and r["last"] <= r["stop"]:
                print(f"  !! {r['symbol']} is at/below its stop ({r['stop']}) - sell rule triggered")


def cmd_history(a):
    from .trading.paper import PaperAccount

    df = PaperAccount().trades()
    print(df.to_string(index=False) if not df.empty else "(no trades yet)")
    if a.csv:
        df.to_csv(a.csv, index=False)


def cmd_backtest(a):
    from .backtest import us
    from .backtest.data import load, split_at_errors
    from .backtest.engine import Rules, run
    from .backtest.signals import replay
    from .config import MARKETS, SETTINGS
    from .data.universe import load_universe

    spec, members = MARKETS[a.market], None
    start = a.start or (us.FIRST_TEST_DAY if a.market == "us" else "2016-01-01")
    if a.market == "us" and start < us.FIRST_TEST_DAY:
        sys.exit(f"US prices start in 2016 and the averages need a year, so --start must be {us.FIRST_TEST_DAY} or later")
    capital = a.capital or SETTINGS.capital[spec.currency]
    since = (pd.Timestamp(start) - pd.DateOffset(months=18)).date().isoformat()  # averages need a run-up
    print("Downloading price histories (first run takes a while)...", file=sys.stderr)
    index_df = load([spec.index_symbol], since)[spec.index_symbol].loc[:a.end]
    if a.market == "us":
        history = us.load_history()
        hist = us.load(history)
        members = us.member_table(history, index_df.index)
    else:
        hist = load(list(load_universe("bursa")["symbol"]), since)
    hist = {s: d.loc[:a.end] for s, d in hist.items() if len(d.loc[:a.end])}
    if a.market == "bursa":
        hist = split_at_errors(hist)  # Bursa's price limits reveal bad prices; the US has no such limits
    print("Replaying the screener for every past day...", file=sys.stderr)
    r = replay(a.market, hist, index_df, start, members=members)
    if r["proposals"].empty:
        sys.exit("no proposals in this period")
    res = run(a.market, hist, r["proposals"], r["statuses"], r["days"], capital,
              Rules(exit=a.exit, market_filter=not a.ignore_market, max_step=a.max_step / 100))
    s = res["stats"]
    print(f"\n{r['days'][0].date()} to {r['days'][-1].date()}, {spec.currency} {capital:,.0f}, after fees and slippage")
    print(f"  return {s['total']:+.1%} ({s['cagr']:+.1%} a year), worst fall {s['max_dd']:.1%}, "
          f"average {s['invested']:.0%} invested")
    if s["trades"]:
        print(f"  {s['trades']} trades, {s['win_rate']:.0%} won, average win {s['avg_win']:+.1%}, "
              f"average loss {s['avg_loss']:+.1%}, average trade {s['avg_trade']:+.2%}")
    if a.market == "us":
        print("Includes stocks that were later delisted. Earnings are not used.")
    else:
        print("Only stocks still listed today are included, so real results would probably have been worse.")
    if a.csv:
        res["trades"].to_csv(a.csv, index=False)
        print(f"saved {a.csv}")


def cmd_papertest(a):
    from .papertest import update

    print(update(a.state, a.start))


def cmd_universe(a):
    from .data.universe import load_universe, update_bursa, update_us

    if a.history:
        from .backtest.us import update_history

        print(f"us history: {update_history()['symbol'].nunique()} symbols saved")
    if a.update:
        for name, fn in (("bursa", update_bursa), ("us", update_us)):
            try:
                print(f"{name}: {len(fn())} symbols saved")
            except Exception as e:
                print(f"{name}: update failed ({e}) - seed list will be used")
    for m in ("bursa", "us"):
        print(f"{m}: {len(load_universe(m))} symbols in universe")


def cmd_shariah(a):
    from .data.shariah import import_pdf

    r = import_pdf(a.pdf)
    print(f"saved {r['count']} Shariah-compliant securities (SC list, {r['edition']})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tradebot", description="Manual-first proposal maker (Bursa / US / BTC)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("market", help="market direction + world situation")
    s.add_argument("--no-news", action="store_true")
    s.set_defaults(fn=cmd_market)

    s = sub.add_parser("scan", help="screen a market for Minervini/O'Neil setups")
    s.add_argument("market", choices=["bursa", "us"])
    s.add_argument("--min-tt", type=int, default=8, help="minimum Trend Template criteria passed (default 8)")
    s.add_argument("--top", type=int, default=25)
    s.add_argument("--csv")
    s.set_defaults(fn=cmd_scan)

    sub.add_parser("btc", help="Bitcoin signal").set_defaults(fn=cmd_btc)

    s = sub.add_parser("price")
    s.add_argument("symbol")
    s.set_defaults(fn=cmd_price)

    s = sub.add_parser("check-us", help="compare Yahoo's US prices with Alpaca's")
    s.add_argument("symbols", nargs="*", help="default: the whole US list")
    s.set_defaults(fn=cmd_check_us)
    s = sub.add_parser("earnings", help="official US earnings from the SEC")
    s.add_argument("symbol")
    s.add_argument("--as-of", help="only reports filed before this day, e.g. 2020-03-01")
    s.set_defaults(fn=cmd_earnings)

    for side in ("buy", "sell"):
        s = sub.add_parser(side, help=f"paper {side}")
        s.add_argument("symbol")
        s.add_argument("qty", type=float)
        s.add_argument("--price", type=float)
        s.add_argument("--stop", type=float)
        s.add_argument("--target", type=float)
        s.add_argument("--note")
        s.add_argument("-y", "--yes", action="store_true", help="skip confirmation prompt")
        s.set_defaults(fn=lambda a, side=side: _order(a, side, "paper"))

    s = sub.add_parser("log", help="record a REAL trade you made at your broker")
    s.add_argument("side", choices=["buy", "sell"])
    s.add_argument("symbol")
    s.add_argument("qty", type=float)
    s.add_argument("--price", type=float, required=True)
    s.add_argument("--stop", type=float)
    s.add_argument("--target", type=float)
    s.add_argument("--note")
    s.add_argument("-y", "--yes", action="store_true")
    s.set_defaults(fn=lambda a: _order(a, a.side, "manual"))

    sub.add_parser("portfolio").set_defaults(fn=cmd_portfolio)
    s = sub.add_parser("history")
    s.add_argument("--csv")
    s.set_defaults(fn=cmd_history)
    s = sub.add_parser("backtest", help="replay the rules on past prices")
    s.add_argument("market", nargs="?", choices=["bursa", "us"], default="bursa")
    s.add_argument("--start", help="default 2016-01-01 for Bursa, 2017-01-03 for the US")
    s.add_argument("--end")
    s.add_argument("--capital", type=float, help="default: your capital setting for that market")
    s.add_argument("--max-step", type=float, default=0,
                   help="skip stocks where one price step costs more than this %% of the price, e.g. 0.7")
    s.add_argument("--exit", choices=["target", "ma50"], default="target",
                   help="target: sell at the stop or +20%%. ma50: stop, or a close under the 50-day average")
    s.add_argument("--ignore-market", action="store_true", help="also buy during a Correction")
    s.add_argument("--csv", help="save the trade list")
    s.set_defaults(fn=cmd_backtest)

    s = sub.add_parser("papertest", help="update the two rule-following Bursa paper accounts")
    s.add_argument("--state", required=True, help="private folder that keeps the signals (never in this repo)")
    s.add_argument("--start", help="first signal day; needed only on the first run")
    s.set_defaults(fn=cmd_papertest)

    s = sub.add_parser("universe")
    s.add_argument("--update", action="store_true")
    s.add_argument("--history", action="store_true", help="rebuild the past S&P 1500 lists from Wikipedia")
    s.set_defaults(fn=cmd_universe)
    s = sub.add_parser("shariah", help="import the SC Shariah-compliant list (PDF)")
    s.add_argument("pdf")
    s.set_defaults(fn=cmd_shariah)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
