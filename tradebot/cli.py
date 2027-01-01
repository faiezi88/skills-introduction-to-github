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
  python -m tradebot risk                   # how close each account is to the portfolio limits
  python -m tradebot history
  python -m tradebot backtest --start 2016-01-01   # would the Bursa rules have made money?
  python -m tradebot backtest us            # the same for US stocks, from 2017 (needs the Alpaca key)
  python -m tradebot papertest --state DIR   # current and improved Bursa rules, side by side
  python -m tradebot papertest --rule calm --state DIR2   # calm-stocks Bursa rules (calm or sector), RM10,000
  python -m tradebot daily bursa --state state --out out   # daily update for the tracker app
  python -m tradebot alert --out out --chat-file FILE     # send that run's alerts to the phone
  python -m tradebot check us --state state --sent FILE --chat-file FILE   # price check during trading
  python -m tradebot universe --update      # refresh Bursa + S&P 1500 lists
  python -m tradebot universe --history     # rebuild the past S&P 1500 lists for the US backtest
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def _btc_backtest(start: str) -> None:
    from .backtest import bitcoin as b

    print("Replaying the signal for every past day (about a minute)...", file=sys.stderr)
    res = b.compare(b.load(), start)
    days = next(iter(res.values()))["curve"].index
    print(f"{days[0].date()} to {days[-1].date()}, in ringgit, all in or all out, {b.COST:.2%} cost per order")
    for name, r in res.items():
        s = b.stats(r["curve"])
        print(f"  {name:<48} {s['cagr']:+7.1%} a year, worst fall {s['max_dd']:6.1%}, {len(r['trades'])} trades")


def cmd_btc(a):
    if a.papertest:
        from .btc_papertest import update

        return print(update(a.papertest, a.start))
    if a.backtest:
        return _btc_backtest(a.start or "2015-05-01")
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
    ignore = getattr(a, "ignore_limits", False)
    pv = acct.preview(a.symbol, side, a.qty, price, a.stop, mode, ignore)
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
        tid = acct.place(a.symbol, side, a.qty, price, a.stop, a.target, note=a.note or "", mode=mode, confirmed=True,
                         ignore_limits=ignore)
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


def cmd_risk(a):
    from .config import SETTINGS
    from .trading.limits import Limits
    from .trading.paper import PaperAccount

    acct, lim = PaperAccount(), Limits.from_settings()
    cap = lambda x: f"{x:.0%}" if x else "off"  # noqa: E731
    for mode in ("paper", "manual"):
        for cur in SETTINGS.capital:
            s = acct.state(cur, mode)
            print(f"\n== {mode.upper()} {cur}: {s.equity:,.2f} ==")
            print(f"  open risk {s.open_risk / s.equity:.1%} of {cap(lim.open_risk)} (loss from cost if every stop is hit)")
            print(f"  below peak {abs(s.drawdown):.1%} (pause at {cap(lim.drawdown)})"
                  + (f" - NEW BUYS PAUSED until {s.paused_until.date()}" if s.paused_until is not None else ""))
            for name, v in sorted(s.sectors.items(), key=lambda x: -x[1]):
                print(f"  {name}: {v / s.equity:.0%} of {cap(lim.sector)}")
            for n in s.notes:
                print(f"  ! {n}")
    print("\nValued at the last daily close (Yahoo, delayed; Bitcoin from Luno or Yahoo).")


def cmd_history(a):
    from .trading.paper import PaperAccount

    df = PaperAccount().trades()
    print(df.to_string(index=False) if not df.empty else "(no trades yet)")
    if a.csv:
        df.to_csv(a.csv, index=False)


def _habits(a, hist, replayed, capital):
    from .backtest.habits import RUNS, compare

    print(f"Comparing the rules over {RUNS} runs per period...", file=sys.stderr)
    res = compare(a.market, hist, replayed, capital, workers=4)
    show = {"cagr": "return a year", "max_dd": "worst fall", "win_rate": "won", "avg_loss": "average loss"}
    table = res.groupby(["period", "rule"], sort=False)[list(show)].median().rename(columns=show)
    print(table.map("{:+.1%}".format).to_string())
    if a.csv:
        res.to_csv(a.csv, index=False)


def _held(a, hist, replayed, capital):
    from .backtest.held import RUNS, compare, paired

    print(f"Comparing the limits over {RUNS} runs per period...", file=sys.stderr)
    res = compare(a.market, hist, replayed, capital, workers=4)
    show = {"cagr": "return a year", "max_dd": "worst fall", "fall_cut": "fall smaller by", "gain": "return change",
            "smaller_fall": "runs with smaller fall", "invested": "invested"}
    p = paired(res)
    table = p[list(show)].rename(columns=show).map("{:+.1%}".format)
    table["stocks held"] = p["held"].round(1)
    print(table.droplevel("market").to_string())
    if a.csv:
        res.to_csv(a.csv, index=False)


def cmd_backtest(a):
    from .backtest import us
    from .backtest.data import load, split_at_errors
    from .backtest.engine import Rules, run
    from .backtest.signals import replay
    from .config import MARKETS, SETTINGS
    from .data.universe import load_sectors, load_universe
    from .trading.limits import Limits

    spec, members = MARKETS[a.market], None
    start = a.start or (us.FIRST_TEST_DAY if a.market == "us" else "2005-01-01" if a.held else "2016-01-01")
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
    if a.habits:
        return _habits(a, hist, r, capital)
    if a.held:
        return _held(a, hist, r, capital)
    res = run(a.market, hist, r["proposals"], r["statuses"], r["days"], capital,
              Rules(exit=a.exit, market_filter=not a.ignore_market, max_step=a.max_step / 100),
              limits=Limits.from_settings() if a.limits else None, sectors=load_sectors())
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
    if a.rule:
        from .calm_papertest import update

        return print(update(a.state, a.start, a.rule))
    from .papertest import update

    print(update(a.state, a.start))


def cmd_universe(a):
    from .data.universe import load_universe, update_bursa, update_sectors, update_us

    if a.history:
        from .backtest.us import update_history

        print(f"us history: {update_history()['symbol'].nunique()} symbols saved")
    if a.update:
        for name, fn in (("bursa", update_bursa), ("us", update_us), ("sectors", update_sectors)):
            try:
                print(f"{name}: {len(fn())} symbols saved")
            except Exception as e:
                print(f"{name}: update failed ({e}) - seed list will be used")
    if a.links:
        from .links import update_links

        print(f"links: {update_links()} symbols saved")
    for m in ("bursa", "us"):
        print(f"{m}: {len(load_universe(m))} symbols in universe")


def cmd_daily(a):
    from .alerts import find_alerts
    from .config import MARKETS, SETTINGS
    from .daily import build_update, load_state, summary, write_update

    state = load_state(a.state)
    docs = build_update(a.market, state)
    alerts = find_alerts(docs, state, a.market)   # also marks the stock documents, so before writing them
    manifest = write_update(docs, state, a.out)
    try:
        from .outlook import market_calls, summary_message

        calls = [] if SETTINGS.demo else market_calls(a.market, docs[f"latest/{a.market}"]["asOf"])
        alerts["summary"] = summary_message(docs, state, a.market, calls)
    except Exception as e:     # a stop alert must go out even when the summary cannot be written
        alerts["summary"] = {"title": f"{MARKETS[a.market].name}: no summary today",
                             "message": "The summary could not be written because of an error in the bot. "
                                        + ("The alerts are complete." if alerts["alerts"] else "There are no alerts.")}
        print(f"PHONE SUMMARY failed: {type(e).__name__}: {e}")
    (manifest.parent / "alerts.json").write_text(json.dumps(alerts, ensure_ascii=False))
    print(summary(docs, a.market))
    for x in alerts["alerts"]:
        print(f"PHONE ALERT {x['text']}")
    print(f"\n{len(docs)} documents ready: {manifest}")


def cmd_study(a):
    from .daily import _clean, apply_settings, load_state, write_update
    from .study import run

    state = load_state(a.state)
    apply_settings(state)
    docs, n = run(a.market, a.out, a.folder)
    manifest = write_update({p: _clean(d) for p, d in docs.items()}, state, Path(a.out) / "study")
    print(f"{n['stocks']} of {n['listed']} listed stocks analysed, {n['saved']} new predictions saved, {n['scored']} finished")
    x = n["advice"]
    print(f"SUGGESTIONS (not backtested): {x['text']} {x['buy']} buy, {x['watch']} watch, {x['skip']} skip."
          + (f" Look first at: {', '.join(x['first'])}" if x["first"] else ""))
    if n["late"]:
        print(f"{n['late']} predictions NOT saved: a later session has already closed, so they would not be fair")
    for r in n["results"]:
        if "ret" in r and r["horizon"] > 1:
            print(f"  {r['symbol']} {r['horizon']} sessions from {r['made']}: {r['ret']:+.1%}. {' '.join(r['why'])}")
    print(f"{len(docs)} documents ready: {manifest}")


def cmd_forecast(a):
    if a.rebuild:
        from .backtest.paths import rebuild

        print({k: len(v) for k, v in rebuild().items()})
    if a.folder:
        from .forecast import review

        print(review(Path(a.folder)))


def cmd_readings(a):
    from .daily import load_state
    from .readings import run

    print(run(load_state(a.state)))


def cmd_alert(a):
    from .alerts import AlertNotSent, find_chat, send, send_run

    try:
        if a.test:
            send("Trading bot test", "Phone alerts work. This is a test, not a trade signal.", a.chat_file)
            print("Test message sent.")
        elif a.find_chat:
            print(f"Saved the chat with {find_chat(a.chat_file)}.")
        else:
            print(send_run(a.out, a.chat_file))
    except (AlertNotSent, OSError) as e:
        sys.exit(f"Alert NOT sent: {e}")


def cmd_check(a):
    from .alerts import AlertNotSent
    from .daily import load_state
    from .intraday import run

    try:
        print(run(a.market, load_state(a.state), a.sent, a.chat_file))
    except AlertNotSent as e:
        sys.exit(f"Alert NOT sent: {e}")


def cmd_shariah(a):
    from .data.shariah import import_pdf

    r = import_pdf(a.pdf)
    print(f"saved {r['count']} Shariah-compliant securities (SC list, {r['edition']})")


def cmd_sentiment(a):
    from .sentiment import macro, report

    if a.study:
        print(report.surge_study(a.market).round(3).to_string(index=False))
        print("\nSectors and their outside drivers:\n" + macro.links_study().to_string(index=False))
        if a.market == "bursa":
            print("\nPinned price pattern, collapses before December 2026 only:", report.pinned_study("2026-11-30"))
        return
    rep = report.analyse(a.market, progress=lambda m: print(f"  {m}...", file=sys.stderr))
    path, old = report.save(rep, a.out)
    print(report.text(rep))
    if changes := report.compare(rep, old):
        print("\nChanged since the last report:\n  " + "\n  ".join(changes))
    b = report.bitcoin()
    fg = b["fear_greed"]
    p = b["price"]
    if p:
        print(f"\nBitcoin: USD {p['close']:,.0f}, {p['r5']:+.0%} in 5 days, {p['r20']:+.0%} in 20 days, {p['off_high']:+.0%} from its 1-year high")
    print(f"Bitcoin: {b['note']}" + (f". Fear & Greed {fg['value']} ({fg['label']}), {fg['week_ago']} a week ago. {b['credit']}" if fg else ""))
    print(f"saved {path}")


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

    s = sub.add_parser("btc", help="Bitcoin signal")
    s.add_argument("--backtest", action="store_true", help="test the signal on past prices against holding")
    s.add_argument("--start", help="first day of the backtest, or of a new paper test")
    s.add_argument("--papertest", metavar="DIR", help="update the pretend-money accounts kept in this private folder")
    s.set_defaults(fn=cmd_btc)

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
        if side == "buy":
            s.add_argument("--ignore-limits", action="store_true", help="place it even if it breaks a portfolio limit")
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
    sub.add_parser("risk", help="portfolio risk limits: open risk, sectors, pause").set_defaults(fn=cmd_risk)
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
    s.add_argument("--limits", action="store_true", help="apply the portfolio risk limits")
    s.add_argument("--exit", choices=["target", "ma50"], default="target",
                   help="target: sell at the stop or +20%%. ma50: stop, or a close under the 50-day average")
    s.add_argument("--ignore-market", action="store_true", help="also buy during a Correction")
    s.add_argument("--csv", help="save the trade list")
    s.add_argument("--habits", action="store_true",
                   help="compare the current rules with four habits of champion traders (backtest/habits.py)")
    s.add_argument("--held", action="store_true",
                   help="compare limits on how many stocks are held at once (backtest/held.py)")
    s.set_defaults(fn=cmd_backtest)

    s = sub.add_parser("papertest", help="update the two rule-following Bursa paper accounts")
    s.add_argument("--state", required=True, help="private folder that keeps the signals (never in this repo)")
    s.add_argument("--rule", choices=["calm", "sector"],
                   help="a calm-stocks rule instead (calm_papertest.py); each needs its own folder")
    s.add_argument("--start", help="first signal day; needed only on the first run")
    s.set_defaults(fn=cmd_papertest)

    s = sub.add_parser("universe")
    s.add_argument("--update", action="store_true")
    s.add_argument("--history", action="store_true", help="rebuild the past S&P 1500 lists from Wikipedia")
    s.add_argument("--links", action="store_true", help="look up every stock's TradingView name (about 2 minutes)")
    s.set_defaults(fn=cmd_universe)
    s = sub.add_parser("sentiment", help="is a move lasting, temporary or hype? (free news and social data)")
    s.add_argument("market", choices=["bursa", "us"])
    s.add_argument("--out", default=".cache/sentiment", help="folder for the daily reports")
    s.add_argument("--study", action="store_true", help="show what past price surges did next, instead of today's report")
    s.set_defaults(fn=cmd_sentiment)
    s = sub.add_parser("daily", help="scan one market and write the tracker app's daily update")
    s.add_argument("market", choices=["bursa", "us"])
    s.add_argument("--state", required=True, help="folder with the app's exported collections")
    s.add_argument("--out", required=True, help="folder for the documents and manifest.json")
    s.set_defaults(fn=cmd_daily)

    s = sub.add_parser("study", help="analysis, chart and saved predictions for each stock of the last daily update")
    s.add_argument("market", choices=["bursa", "us"])
    s.add_argument("--state", required=True, help="the --state folder of the daily run")
    s.add_argument("--out", required=True, help="the --out folder of the daily run; writes to its study folder")
    s.add_argument("--folder", required=True, help="private folder with the prediction record; never in this repo")
    s.set_defaults(fn=cmd_study)
    s = sub.add_parser("forecast", help="how the saved predictions did, against a simple guess")
    s.add_argument("--folder", help="private folder with the prediction record")
    s.add_argument("--rebuild", action="store_true", help="rebuild data/paths.npz from past prices (about 10 minutes)")
    s.set_defaults(fn=cmd_forecast)
    s = sub.add_parser("readings", help="score the logged chart readings against the other listed stocks")
    s.add_argument("--state", required=True, help="folder with the app's exported collections (needs days.json)")
    s.set_defaults(fn=cmd_readings)
    s = sub.add_parser("alert", help="send a daily run's alerts and summary to the phone through Telegram")
    s.add_argument("--chat-file", required=True, help="private file holding the Telegram chat number; never commit it")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", help="the --out folder of the daily run")
    g.add_argument("--test", action="store_true", help="send a test message instead")
    g.add_argument("--find-chat", action="store_true", help="first set-up: save the chat of whoever wrote to the bot")
    s.set_defaults(fn=cmd_alert)
    s = sub.add_parser("check", help="price check of followed stocks and buy setups while the market is open")
    s.add_argument("market", choices=["bursa", "us"])
    s.add_argument("--state", required=True, help="folder with the app's exported collections")
    s.add_argument("--sent", required=True, help="private file that remembers today's alerts; never commit it")
    s.add_argument("--chat-file", help="private file holding the Telegram chat number; leave out to only show the result")
    s.set_defaults(fn=cmd_check)
    s = sub.add_parser("shariah", help="import the SC Shariah-compliant list (PDF)")
    s.add_argument("pdf")
    s.set_defaults(fn=cmd_shariah)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
