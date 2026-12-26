# 📈 Tradebot: manual-first proposal maker

A free, open-source trading assistant for **Bursa Malaysia**, **US stocks** and **Bitcoin**,
built on the methods of **Mark Minervini (SEPA / Trend Template / VCP)** and
**William O'Neil (CAN SLIM)**.

The bot **proposes** trades. **You decide.** Nothing is ever executed without your confirmation,
and Phase 1 trades only with paper money (or logs real trades you made at your own broker).

> ⚠️ Decision support and education only, not financial advice. Always paper-trade first.

## What it does

1. **Market check (O'Neil's "M")**: KLCI, S&P 500, Nasdaq and BTC are classified as
   🟢 Confirmed Uptrend / 🟡 Under Pressure / 🔴 Correction, using distribution days,
   follow-through days and moving averages. It then suggests how invested you should be.
2. **World situation**: VIX, US 10Y yield, USD/MYR, Brent oil, US dollar index and gold,
   each with a short reading, plus free RSS headlines.
3. **Screener**:
   - **RS rating** (1–99), ranked against the *whole* universe (IBD-style weighting)
   - **Minervini Trend Template**: all 8 Stage-2 criteria
   - **VCP detection**: contracting pullbacks, volume dry-up, pivot (buy point)
   - **CAN SLIM score**: C, A, N, S, L, I, M (fundamentals where free data exists)
   - **Liquidity filter**: Bursa ≥ RM1M/day and ≥ RM0.30; US ≥ $10M/day and ≥ $10
4. **Proposal**: action (BUY SETUP / WATCH / EXTENDED), style (Swing VCP / Position CAN SLIM),
   entry (pivot), stop (below last contraction, **max 8%**), +20% target and **position size**
   from your risk per trade (Bursa rounded to 100-share lots). Size is scaled down when the
   market is weak.
5. **Shariah remark**: `yes / no / ?` per Bursa stock. It's a remark only; filtering is optional.
6. **Paper trading + journal**: preview → risk checks → confirm → SQLite journal.
   Real trades you place at your broker can be **logged** separately.
7. **Bitcoin signal**: trend criteria and market state for BTC/MYR (Luno).

## Free data sources

| Market | Source | Key needed | Notes |
|---|---|---|---|
| Bursa | Yahoo Finance (`yfinance`, `.KL`) | No | ~15 min delayed, unofficial; cached locally |
| US | Yahoo Finance | No | S&P 1500 universe from Wikipedia |
| US price check | [Alpaca](https://alpaca.markets) Basic plan | Yes, free | Optional. Compares the last year of Yahoo prices; history from 2016 |
| US earnings | [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) | No, but needs a contact email | Optional. Official EPS with filing dates |
| Bitcoin | Luno via [`ccxt`](https://github.com/ccxt/ccxt) | No (public data) | Falls back to Yahoo `BTC-USD` |
| Macro | Yahoo (VIX, yields, FX, oil, gold) | No | |
| News | RSS feeds (`tradebot/config.py`) | No | Edit the list freely |

## Install (on your own computer)

```bash
git clone <this repo> tradebot && cd tradebot
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # set capital & risk settings
python -m tradebot universe --update   # full Bursa list + S&P 1500 (one-off, re-run monthly)
```

## Use it

**Dashboard (recommended)**
```bash
streamlit run app/dashboard.py
```
Tabs: 🌍 Market · 🔎 Proposals · 📊 Chart · 🛒 Trade · 💼 Portfolio · 📒 Journal

**Command line**
```bash
python -m tradebot market                 # market direction + world + headlines
python -m tradebot scan bursa             # proposals for Bursa
python -m tradebot scan us --min-tt 7     # include near-misses (7/8 criteria)
python -m tradebot btc                    # Bitcoin signal (--backtest: test it on past prices)
python -m tradebot price 1155.KL
python -m tradebot buy 7277.KL 1000 --price 1.25 --stop 1.16   # paper trade
python -m tradebot log buy 1155.KL 100 --price 9.80 --stop 9.10  # record a REAL trade
python -m tradebot portfolio
python -m tradebot history --csv journal.csv
```

**Tracker app (daily, automatic)**: `python -m tradebot daily bursa --state DIR --out DIR` writes the update
for the private web app in [`tracker/`](tracker/README.md), which records your trades and Buy/Watch/Skip decisions.

**Offline demo** (synthetic data, no internet): set `TRADEBOT_DEMO=1`.

Best time to scan: after Bursa closes (after 5pm MYT), and in the Malaysian morning after the US close.
The first full scan downloads ~1,000 Bursa histories; later runs use the local cache.

## Optional US sources

Put these in `.env` (never in the code; this repository is public):
- **Alpaca**: `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY` from a free account. `scan us` then marks each
  proposal `ok` or `differs`, and `python -m tradebot check-us` compares the whole list. A warning never changes
  the action. The bot only reads prices from Alpaca and has no order code for it.
- **SEC**: `SEC_CONTACT`, an email address sent to the SEC with each request, which its access rules ask for.
  `scan us` then uses official earnings for C and A, unless Yahoo has a newer quarter.
  `python -m tradebot earnings AAPL --as-of 2020-03-01` shows only what had been filed by then.

Q4 is worked out as the full year minus nine months, because companies don't report it separately.

## Project layout

```
tradebot/
  config.py              markets, risk settings, indicators, news feeds
  data/                  providers (Yahoo, ccxt/Luno, demo), alpaca, sec, cache, universes
  analysis/              indicators, trend_template, rs, vcp, canslim, market
  strategy/proposals.py  the proposal maker
  daily.py               daily update for the tracker app
  trading/               risk checks, paper account + journal
  news/headlines.py      free RSS headlines
  cli.py                 command line
app/dashboard.py         Streamlit UI
tracker/                 private web app + daily run steps
data/universe/           stock lists + Shariah overlay
tests/                   pytest suite (runs offline)
```

## Market sentiment

`python -m tradebot sentiment bursa` (or `us`) judges whether a move looks lasting, temporary or like
hype. Sources, rules and test results: [docs/sentiment.md](docs/sentiment.md).

## Known limitations
- Scans use completed trading days only; today's bar is ignored until after the close.
- Yahoo often blocks profile data, so CAN SLIM "I" (institutional ownership) may show no data.
- The VCP detector is a heuristic. Always confirm on the chart.
- The Shariah list must be re-imported from the SC PDF twice a year (`python -m tradebot shariah list.pdf`). See `data/universe/README.md`.

## Bitcoin backtest

Luno's daily bars need a key, so the bot uses Yahoo `BTC-USD` at each day's USD/MYR rate.

`python -m tradebot btc --backtest --start 2018-01-01`. Real daily prices in ringgit to 23 December 2026, all in or
all out, 0.70% cost per order (Luno's 0.60% taker fee plus 0.10% assumed slippage). Return a year / worst fall:

| | From May 2015 | From January 2018 |
|---|---|---|
| Bot signal, with its buy point and stop | +49.7% / -67% | +12.9% / -52% |
| Bot signal only | +52.1% / -66% | +14.2% / -59% |
| Above the 200-day average | +58.0% / -65% | +16.9% / -62% |
| 50-day above the 200-day average | +49.2% / -69% | +8.5% / -69% |
| Just holding | +59.7% / -83% | +15.2% / -81% |

The bot's signal reduced the falls but did not beat holding or the plain 200-day average. Over 92 overlapping
four-year periods it returned more than holding in 10%. It made only 12 trades, and one (2015 to 2018) made most of
the gain, so nothing here is statistically proven. Prices are Yahoo's world average, not Luno's own.

**Paper test.** `python -m tradebot btc --papertest DIR` follows the bot's signal, the 200-day average and holding with
RM10,000 of pretend money each (`--start` on the first run only). It catches up on missed days, saves each day's
decision once and never recalculates it. Keep `DIR` outside this public repository.

## Roadmap
- **Phase 2**: AI "world situation" summary of headlines (Claude API, optional), sell-rule monitor.
  Phone alerts for buy points, stops and market direction are built: see `tracker/README.md`.
- **Phase 3**: backtesting the screener on past data (win rate, drawdown, expectancy).
- **Phase 4** (optional): broker connections: Alpaca paper (US), Luno (BTC), with kill switch & loss limits.

Run tests: `pytest -q`
