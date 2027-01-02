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
   market is weak. A stock more than 25% above its 50-day average is labelled EXTENDED, unless its market is in a
   Correction (then every stock is WATCH). Alerts say not to chase it (`TRADEBOT_MAX_ABOVE_MA50`, 0 = off).
   It is only a label: the backtest and paper test still trade these stocks.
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

**Portfolio limits**
```bash
python -m tradebot risk        # how close each account is to its limits
```
| Limit | Default | Setting in `.env` (0 = off) |
|---|---|---|
| Total loss from cost if every stop is hit | 6% of the account | `TRADEBOT_MAX_OPEN_RISK` |
| One sector | 25% of the account | `TRADEBOT_MAX_SECTOR_PCT` |
| Pause new buys after a fall from the peak | 10%, for 30 days | `TRADEBOT_PAUSE_DRAWDOWN`, `TRADEBOT_PAUSE_DAYS` |

A paper buy that breaks a limit is refused, with the largest buy that fits, unless you add `--ignore-limits`.
Logging a real trade only warns. Selling is never limited. MYR (Bursa and Bitcoin) and USD are separate accounts.
After a pause, the peak is measured again from the account's value on that day. Past values use dividend-adjusted
closes, so the peak can be slightly low. Sectors: `data/universe/sectors.csv` (Yahoo, and GICS from Wikipedia).

**Backtest**
```bash
python -m tradebot backtest --start 2016-01-01 --capital 10000 --csv trades.csv   # Bursa
python -m tradebot backtest us --capital 5000 --csv us-trades.csv                 # US, from 2017
```
The US test needs the Alpaca key and takes about 20 minutes the first time. The rest of this section is about Bursa.
Replays the live screener for each past day and trades its buy setups (EXTENDED ones too) with Moomoo MY fees and one price
step of slippage. Add `--limits` to apply the portfolio limits (US too). See the backtest results below.

**Paper test** (Bursa: current rules beside improved rules, RM10,000 each, no real orders)
```bash
python -m tradebot papertest --state ~/papertest --start 2026-12-24   # --start on the first run only
```
Run it after any close; it catches up on missed sessions. Signals are saved once and never recalculated.
Improved rules: skip stocks whose price step is over 0.7%, and sell below the 50-day average instead of at +20%.

**Paper tests of two calm-stocks rules** (Bursa, one RM10,000 account each, no real orders)
```bash
python -m tradebot papertest --rule calm --state ~/papertest-calm --start 2026-12-31      # --start on the first run only
python -m tradebot papertest --rule sector --state ~/papertest-sector --start 2026-12-31
```
Both look every 21 trading days at the calmer half of the traded stocks, hold whole lots, and hold only cash (2.5% a
year) while the KLCI is under its 200-day average.
- `calm`: the 10 that rose most in 12 months, leaving out the last month; each is kept until it leaves the first 20.
- `sector`: the 5 that rose most in 126 trading days (six months) inside the 3 sectors that rose most; each is kept
  until it leaves the first 10.

Backtest after fees, middle of 21 start days, KLCI with dividends beside it:

| Rule | 2002-2015 a year | Worst fall | 2016-2026 a year | Worst fall |
|---|---|---|---|---|
| `calm` | 12.5% (KLCI 10.3%) | -23% (-44%) | 6.8% (KLCI 2.9%) | -26% (-31%) |
| `sector` | 13.7% (KLCI 10.3%) | -34% (-44%) | 10.2% (KLCI 2.9%) | -32% (-31%) |

The evidence is weak: these are the best of about 90 versions tried, and `sector` was noticed only after its 2016-2026
result was seen (the version chosen by the plan failed). Without its 10 best stocks `sector` trails the KLCI in both
periods. Failed companies are missing from the prices, and both rules lost to the S&P 500 on US stocks. With whole
lots, which these tests use, 2016-2026 was usually up to 1 point a year lower for `sector` and 1 to 2 for `calm`.
The bot's proposals do not use these rules.

**Tracker app (daily, automatic)**: `python -m tradebot daily bursa --state DIR --out DIR` writes the update
for the private web app in [`tracker/`](tracker/README.md), which records your trades and Buy/Watch/Skip decisions.

**Chart readings** (remarks only): the daily update reads every listed and followed stock for five chart patterns,
seven candlesticks and, on holdings, four warnings (`tradebot/analysis/patterns.py`). They never change a proposal, and
the paper test does not use them. A stock without a complete pattern gets a description of its unfinished shape, what is
missing and its latest candle; that text is no signal and is not scored. `python -m tradebot readings --state DIR` scores the saved readings after 20 sessions.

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
  analysis/              indicators, trend_template, rs, vcp, canslim, market, patterns
  strategy/proposals.py  the proposal maker
  backtest/              replays the proposal maker on past prices
  readings.py            scores the logged chart readings
  daily.py               daily update for the tracker app
  trading/               risk checks, portfolio limits, paper account + journal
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

## Do chart patterns and candlesticks help?

Not reliably, on past prices. Average gain over the next 20 sessions against the other stocks listed the same day, in
percentage points, before costs and without stops (real daily prices; ± is the 95% margin):

| Signal | Bursa 2016-2026 | US 2017-2026 |
|---|---|---|
| Pattern breakout on 1.4x volume | +0.39 ± 0.84 | -0.14 ± 0.26 |
| Any 20-day high on 1.4x volume | +0.87 ± 0.74 | +0.01 ± 0.27 |
| Confirmed bullish candle in its place | -0.55 ± 1.06 | -0.38 ± 0.31 |

This was a quick study with earlier versions of the detectors. The bot's versions are stricter (frozen buy points, a rounded
cup, flat bases only near the 52-week high) and have not been backtested. All of 2016-2026 has been looked at, so only
the readings logged from now on can show whether a pattern helps. The bar was set beforehand: 200 confirmed cases
over at least 12 months, and a gain larger than its margin.

## Predictions: what can be said about next week?

Each listed stock gets a page with a technical and company analysis, a chart of its last 60 sessions, and the range
predicted for the next 20 (`tradebot/study.py`, `tradebot/forecast.py`). The odds are counted from what stocks that passed the
same screen did next (`data/paths.npz`: 115,441 Bursa cases from 2016 and 523,751 US cases from 2017, sampled to 4,000 each),
measured in each stock's own volatility. Checked on 2022-2026 prices with odds taken only from the years before:

| | Bursa | US |
|---|---|---|
| Price ended inside the 80% range, after 5 / 20 sessions | 81% / 80% | 79% / 79% |
| Buy point first within 5 sessions, when we would have said 25% / 45% / about 67% | 24% / 45% / 65% | 29% / 44% / 61% |
| Stop first within 20 sessions, when we would have said 25% / 45% / 69% | 23% / 45% / 70% | 29% / 51% / 75% |
| Rose after 5 sessions, all cases from 2022 | 47% | 51% |
| Error score of up or down, simple guess / nine chart measures fitted to the past (lower is better) | 0.2494 / 0.2487 | 0.2505 / 0.2517 |

So the ranges and the odds of reaching a level are usable (US stops were hit up to 6 points more often than said), and **up or
down is close to a coin flip**. The bot's own signs for and against made the US odds worse in a replay (0.2505 to 0.2523) and did
nothing on Bursa, so they do not change the odds or the chart. What they would say is saved as a second opinion and scored too.
Company accounts, patterns and candles have no such test. The cases overlap, so they are far fewer independent ones than the
counts suggest, and Bursa's leave out delisted companies. Quiet stocks ended inside the range a little less often (75% to 79%).
Bitcoin uses its own past days since 2015: 81% / 80% inside from 2022 on, but its rises became less frequent (50%, against
58% to 60% before).

`tradebot/suggest.py` turns the analysis into one suggestion per stock: Possible buy, Watch or Skip, with reasons for and against.
Skip means a warning sign (loss, falling profit, failed pattern, stretched price, selling volume) or no strong growth. A possible
buy needs the market in an uptrend, a buy setup and no results known to be due within a week (Bursa dates are mostly missing). It is **not backtested**, and since these signs did
not predict up or down above, it may not help. It is saved with each new prediction, so the review can compare Watch with Skip, leaving out
skips caused by missing data or the account's size.

Every prediction is saved when it is made, never edited, and scored after 5 and 20 sessions against the simple guess and the
index. One stock has one open prediction per length, so a single move is not counted twice. No verdict is given, and no rule
changes, before 50 finished predictions over at least 8 separate periods (8 weeks for 5 sessions, 8 blocks of 4 weeks for 20). A
prediction is refused when a later session has already closed. Stock returns include dividends and the indices don't. Rebuild the odds with `python -m tradebot forecast --rebuild`.

## What did big winners look like before they doubled?

Every traded stock was looked at once a week (Bursa since 2002, US since 1989, real daily closes) and followed for a year.
On Bursa 6.5% doubled and 12.5% fell by half first; in the US 4.1% and 7.8%. Signs were chosen on the older years only.
In the held-back years, a list of the best 20 would have doubled 12.0% of the time on Bursa (all stocks 6.9%) and 15.5% in
the US (all 4.7%, equally volatile stocks 11.4%). So most look-alikes do not double. The pass mark was set first, but the
count was changed from monthly to weekly after the first held-back results were seen, so this is evidence, not proof.
There are no fees, stops or position sizes in it. `tradebot/winners.py` makes the daily list for the app's Winners page,
which also shows the charts, patterns and lessons. Bursa companies that were delisted are missing.

## Backtest result (Bursa, January 2016 to 24 December 2026)

Middle of 80 runs. Each run skips a random 10% of the signals, because one missed trade changes every later one and a
single run can be lucky. "Most runs" is the middle 80%: it shows how much luck in picking trades matters on these past
prices, not the chance of a future result. The random-stock runs also shuffle which stock is bought first.

| | Return a year | Most runs | Worst fall (middle run) |
|---|---|---|---|
| Bot rules, RM10,000 | +1.7% | -1.3% to +4.3% | -35% |
| Bot rules, RM100,000 | +4.4% | +1.7% to +6.7% | -33% |
| Random liquid stocks, same entries and exits, RM10,000 | -5.1% | -8.2% to -3.0% | -52% |
| Random liquid stocks, same entries and exits, RM100,000 | -1.6% | -3.5% to +0.5% | -36% |
| KLCI ETF (0820EA) with dividends | +1.8% | | -29% |

With RM10,000 the bot made about the same as the ETF, with a deeper fall: 46% of runs beat it. The selection rules
beat random picks, but the average trade made only about +0.2% with RM10,000, and fees and slippage take most of the gain.
Not tested: earnings (C and A in CAN SLIM), because free sources have no point-in-time history. Delisted stocks are
missing, which flatters the result. An earlier version of this page gave +2.8% a year from one run, with a slippage error.

**Improvements tried.** 31 variants were compared on 2016-2026, then the most promising were checked on 2005-2015. Both
periods have now been looked at, so neither is an unseen test. RM10,000, middle of 80 runs (most runs), run as above:

| | 2005-2015 | 2016-2026 |
|---|---|---|
| Current rules | +7.5% (+5.2 to +10.5) | +1.7% (-1.3 to +4.3) |
| Skip stocks whose price step is over 0.7% (`--max-step 0.7`) | +7.9% (+6.0 to +10.6) | +4.8% (+2.2 to +6.4) |
| ...and sell under the 50-day average (`--exit ma50`) | +6.4% (+5.2 to +8.7) | +6.3% (+4.1 to +9.7) |
| ...and also buy in a Correction (`--ignore-market`) | +9.8% (+7.1 to +13.3) | +21.3% (+13.9 to +26.4), mostly 2020-21, worst fall -52% |

Skipping stocks more than 25% above their 50-day average (now labelled EXTENDED in the scan) moved the current rules to +9.7% and +2.9%, and the improved
rules (the third row) to +6.1% and +6.9%. The KLCI rose 5.9% a year in 2005-2015 before dividends. No variant is proven better. Paper trade before relying on one.

**Portfolio limits (6% open risk, 25% a sector, pause at -10%).** Bursa prices, RM10,000, after fees and slippage.
Median of 80 runs; each run skips a random 10% of the signals, the same ones with and without the limits:

| | Return a year, without / with | Worst fall, without / with | Worst fall was smaller in |
|---|---|---|---|
| Current rules, 2005-2015 | +7.9% / +8.5% | -32% / -27% | 70% of runs |
| Current rules, 2016-2026 | +1.3% / +0.4% | -36% / -29% | 78% of runs |
| Improved rules, 2005-2015 | +7.2% / +7.9% | -37% / -32% | 81% of runs |
| Improved rules, 2016-2026 | +6.2% / +8.3% | -32% / -30% | 71% of runs |

The limits usually made the worst fall a few points smaller, but it was still around 30%. The pause does not cap losses at
10%: buying resumes after 30 days, and several smaller falls can add up. The limits did not reliably change the return, and the
direction depends on the rules. The current rules in 2016-2026 earned less with the limits in about two of three runs,
typically 0.7 to 1.4 points a year (repeated on a second price download). The improved rules typically gained about 1.9 points in
the same years. No single limit is proven.

All runs reuse one price history, so the shares measure luck in which stocks were bought, not odds for the future. Delisted
stocks are missing, and today's sectors were used for past years.

**The same limits on US stocks.** Real Alpaca prices, delisted stocks included, USD5,000, current rules. Median of 100 runs made
the same way. Costs are Moomoo MY's fees, 0.05% slippage and Malaysian stamp duty (RM1 per RM1,000 on each order, at RM4.2 a dollar):

| | Return a year, without / with | Worst fall, without / with | Return was higher in | Worst fall was smaller in |
|---|---|---|---|---|
| 2017-2026 | -3.2% / -1.7% | -44% / -40% | 67% of runs | 65% of runs |
| 2017-2021 | -2.3% / -1.6% | -33% / -30% | 56% of runs | 67% of runs |
| 2022-2026 | -2.8% / +0.8% | -27% / -21% | 75% of runs | 87% of runs |

The limits made the worst fall smaller in about two of three runs or more. The return was often better too, but not reliably: for
2017-2026 the middle 80% of runs changed by between -2.5 and +5.5 points a year. The gain is probably partly lower fees, because
the limits make fewer trades. The rules still lost money over the whole period, while an S&P 500 fund made about 13.8% a year. The
+0.8% for 2022-2026 is one period and not evidence of a profit. All runs reuse one price history.

A separate check with its own price download and 71 runs, on the same test engine, gave -2.9% / -1.9% and -44% / -40% for
2017-2026. Left out: the cost of changing ringgit to dollars. Ten splits and spin-offs were still wrong in the prices used here.

The US backtest section gives -2.9% for the same rules without limits: it varies the runs another way and has those splits fixed.

**The same limits on Bitcoin.** Yahoo `BTC-USD` in ringgit to 25 December 2026, 0.70% cost per order, Bitcoin alone in a RM10,000
account. A buy over a limit is cut to the size that fits:

| | From May 2015, return a year / worst fall | From January 2018 |
|---|---|---|
| All cash in each buy, no limits | +49.7% / -67% | +12.9% / -52% |
| All cash wanted, limits on (at most 25% a buy) | +26.8% / -63% | +5.4% / -32% |
| Bot's own size (1% risk, at most 25%), limits on or off | +17.5% / -59% | +4.0% / -27% |

The 25% limit does nearly all of this, by putting less money in. The limits check new buys only and never trim a winner: Bitcoin
still grew to 96% of the account in December 2017 in the second row, and to 89% at the bot's own size. This rests on one price history and only about 12 buys.
Not tested: Bitcoin and Bursa stocks sharing one ringgit account.

## Backtest result (US, January 2017 to 24 December 2026)

After Moomoo MY fees, Malaysian stamp duty (at RM4.2 per dollar) and 0.05% slippage per order, starting with USD5,000.
Each version ran 60 to 100 times with random changes to the ranking (normal, 3 points), because a single run depends a
lot on which of ~180 daily setups gets the cash. "Usual range" is the 10th to 90th percentile.

| | Return a year (median) | Usual range | Worst fall (median) |
|---|---|---|---|
| Current rules | -2.9% | -5.4% to +0.2% | -43% |
| Current rules, ranking also uses SEC earnings filed by then | -3.1% | -6.7% to -0.4% | -48% |
| Sell under the 50-day average instead of at +20% | -6.0% | -8.5% to -2.2% | -53% |
| ...and also buy in a Correction | -8.4% | -12.4% to -4.5% | -66% |
| VCP setups only | -3.3% | -5.9% to +0.8% | -45% |
| Current rules, USD25,000 / USD100,000 | -0.3% / -0.2% | -3.4% to +2.8% / -4.1% to +3.5% | -35% / -35% |
| Current rules, no fees or slippage | +1.0% | -1.3% to +4.1% | -32% |
| Random liquid stocks, same entries and exits | +1.1% | -2.4% to +4.5% | -29% |
| S&P 500 ETF (SPY), dividends taxed at 30% | +13.8% | | -34% |

**The rules lost badly to holding the index, and did not beat random liquid stocks.** The proposed stocks rose slightly
less than the average liquid S&P 1500 stock over the next month (-0.4 points, within the range of luck). Costs take
about 4 points a year on a small account, but even without them the rules are far behind the index.
Earlier versions of this table showed -1.5% for the current rules, mostly because they left out Malaysian stamp duty
(about 1.1 points a year at USD5,000; the rest is ten price fixes and luck), and before that +0.7%, the median of only 12 runs.

US buy setups therefore carry a backtest warning in the scan, the dashboard and each proposal's reasons.

How it was tested:
- Prices are Alpaca's, from all US exchanges. `data/universe/us_history.csv` holds the S&P 1500 members at the start of
  each quarter, taken from old versions of Wikipedia's lists, so delisted companies are included.
- `us_price_fixes.csv` lists 68 splits and spin-offs that Alpaca misses or adjusts the wrong way. Smaller ones may remain.
- Small caps join in October 2018, when Wikipedia's S&P 600 list begins, and that list was partly out of date until 2021.
- Not included: currency conversion, tax on dividends in the bot's own trades, institutional ownership (I).

## Champion habits tested (Bursa and US)

`python -m tradebot backtest --habits` (add `us` for the US) compares the current rules with four habits of champion
traders. Rules and pass mark were fixed before the runs; see `tradebot/backtest/habits.py`, which also records two later
corrections to the method. Median of 100 runs with random tie-breaking, after fees and slippage, return a year / worst fall:

| | Bursa 2016-2026, RM10,000 | US 2017-2026, USD5,000 |
|---|---|---|
| Current rules | +1.7% / -32% | -2.2% / -42% |
| Sell a failed breakout within 10 sessions | -29.8% / -98% | -17.2% / -85% |
| Stop to breakeven after +10% | +0.7% / -31% | -2.6% / -39% |
| Half at +20%, rest under the 50-day average | +3.0% / -30% | -1.9% / -36% |
| Risk 0.5% while the last 10 trades lost | -0.6% / -40% | -2.0% / -39% |
| Risk 0.5% always (comparison) | -15.8% / -88% | -4.8% / -47% |

**None passed**, so the rules are unchanged. Selling half at +20% is an unproven lead on Bursa only: its extra gain came
mostly in 2020, and without its ten best stocks both versions lost money (a check on 12 runs). Skipping a random 10% of
signals gave the same verdicts. The current-rules figures differ from the sections above because orders here use only the
cash and holdings of the previous close, and only the order of equal scores is random, not the scores themselves.
The US column was made before stamp duty was added to the US fees.

## Limit on stocks held tested (Bursa and US)

`python -m tradebot backtest --held` (add `us` for the US) limits how many stocks are held at once. The limits and the
pass mark were fixed before the runs; see `tradebot/backtest/held.py`. Median of 100 paired runs, each leaving out a random
10% of signals, after fees and slippage (with US stamp duty). Return a year / worst fall / average share of the account invested:

| | Bursa 2016-2026, RM10,000 | US 2017-2026, USD5,000 | Bursa 2005-2015 |
|---|---|---|---|
| Current rules | +0.5% / -35% / 41% | -2.4% / -43% / 63% | +7.7% / -31% / 56% |
| At most 6 stocks | -1.0% / -34% / 34% | -3.8% / -44% / 49% | +7.4% / -30% / 46% |
| At most 5 stocks | -0.7% / -30% / 29% | -3.2% / -39% / 42% | +5.5% / -28% / 39% |
| At most 4 stocks | 0.0% / -24% / 23% | -1.8% / -32% / 34% | +4.4% / -20% / 30% |
| At most 3 stocks | -0.6% / -22% / 18% | -0.5% / -23% / 26% | +3.6% / -15% / 23% |
| At most half invested (comparison) | -0.7% / -25% / 27% | -1.7% / -31% / 37% | +4.3% / -19% / 32% |

**Only the limit of 4 passed, and the gain comes from having less money in the market, not from holding fewer stocks.**
Capping the money invested gave about the same fall. In a separate check, the current rules scaled down to the same money
invested fell less than the 4-stock version in 80% of runs. The limit does not make the rules profitable, and it cost 3 to
4 points a year in 2005-2015, when they did make money.

The pass is narrow. Every open order takes a place here, filled or not, so 4 places hold only 2 to 3 stocks on average. If
only filled orders count, the limit of 4 fails on Bursa (-1.0% a year, worst fall -29%). Delisted stocks are missing from
the Bursa test. All these years have been looked at before, so only paper trading can confirm a limit.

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
- **Phase 3**: Bursa and US backtests done; improve the rules on older data and confirm on unseen years.
- **Phase 4** (optional): broker connections: Alpaca paper (US), Luno (BTC), with kill switch & loss limits.

Run tests: `pytest -q`
