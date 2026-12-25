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
python -m tradebot btc                    # Bitcoin signal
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
| Total loss if every stop is hit | 6% of the account | `TRADEBOT_MAX_OPEN_RISK` |
| One sector | 25% of the account | `TRADEBOT_MAX_SECTOR_PCT` |
| Pause new buys after a fall from the peak | 10%, for 30 days | `TRADEBOT_PAUSE_DRAWDOWN`, `TRADEBOT_PAUSE_DAYS` |

A paper buy that breaks a limit is refused, with the largest buy that fits, unless you add `--ignore-limits`.
Logging a real trade only warns. Selling is never limited. MYR (Bursa and Bitcoin) and USD are separate accounts.
After a pause, the peak is measured again from the account's value on that day. Past values use dividend-adjusted
closes, so the peak can be slightly low. Sectors: `data/universe/sectors.csv` (Yahoo, and GICS from Wikipedia).

**Backtest** (Bursa only)
```bash
python -m tradebot backtest --start 2016-01-01 --capital 10000 --csv trades.csv
```
Replays the live screener for each past day and trades its BUY SETUPs with Moomoo MY fees and one price
step of slippage. Add `--limits` to apply the portfolio limits. See "Backtest result" below.

**Paper test** (Bursa: current rules beside improved rules, RM10,000 each, no real orders)
```bash
python -m tradebot papertest --state ~/papertest --start 2026-12-24   # --start on the first run only
```
Run it after any close; it catches up on missed sessions. Signals are saved once and never recalculated.
Improved rules: skip stocks whose price step is over 0.7%, and sell below the 50-day average instead of at +20%.

**Offline demo** (synthetic data, no internet): set `TRADEBOT_DEMO=1`.

Best time to scan: after Bursa closes (after 5pm MYT), and in the Malaysian morning after the US close.
The first full scan downloads ~1,000 Bursa histories; later runs use the local cache.

## Project layout

```
tradebot/
  config.py              markets, risk settings, indicators, news feeds
  data/                  providers (Yahoo, ccxt/Luno, demo), cache, universes
  analysis/              indicators, trend_template, rs, vcp, canslim, market
  strategy/proposals.py  the proposal maker
  backtest/              replays the proposal maker on past prices
  trading/               risk checks, portfolio limits, paper account + journal
  news/headlines.py      free RSS headlines
  cli.py                 command line
app/dashboard.py         Streamlit UI
data/universe/           stock lists + Shariah overlay
tests/                   pytest suite (runs offline)
```

## Backtest result (Bursa, January 2016 to 24 December 2026)

| | Return a year | Worst fall |
|---|---|---|
| Bot rules, RM10,000 | +2.8% | -35% |
| Bot rules, RM100,000 | +3.8% | -38% |
| Random liquid stocks, same entries and exits, RM100,000 (average of 20 runs) | -1.8% | -36% |
| KLCI ETF (0820EA) with dividends | +1.8% | -29% |

The selection rules beat random picks, but the average trade (about +0.7%) is too small to tell apart from luck,
and fees and slippage take most of the gain. Not tested: earnings (C and A in CAN SLIM), because free
sources have no point-in-time history. Delisted stocks are missing, which flatters the result.

**Improvements tried.** 31 variants were compared on 2016-2026, then three were checked once on 2005-2015, which
had not been looked at before. Return a year with RM10,000, median of 12 runs with random tie-breaking:

| | 2005-2015 (unseen) | 2016-2026 |
|---|---|---|
| Current rules | +8.5% | +0.3% |
| Skip stocks whose price step is over 0.7% (`--max-step 0.7`) | +7.1% | +4.9% |
| ...and sell under the 50-day average (`--exit ma50`) | +7.9% | +8.0% |
| ...and also buy in a Correction (`--ignore-market`) | +10.8% | +23.3% (mostly 2020-21) |

The KLCI rose 5.9% a year in 2005-2015 before dividends. No variant is proven better. Paper trade before relying on one.

**Portfolio limits (6% open risk, 25% a sector, pause at -10%).** Bursa prices, RM10,000, after fees and slippage,
median of 40 runs with random tie-breaking:

| | Return a year, without / with | Worst fall, without / with |
|---|---|---|
| Current rules, 2005-2015 | +6.1% / +6.3% | -32% / -29% |
| Current rules, 2016-2026 | +2.2% / +0.7% | -33% / -30% |
| Improved rules, 2005-2015 | +6.3% / +12.3% | -36% / -26% |
| Improved rules, 2016-2026 | +9.3% / +9.1% | -32% / -29% |

The worst fall was usually a little smaller. No single limit did that consistently, and the change in return is not
consistent either, so don't expect more profit. Results depend heavily on which stock is bought first: with the ranking
shuffled more (up to 2 points), the current rules without limits returned -1.1% a year in 2016-2026. The pause does not cap losses at 10%: buying resumes after 30 days and several smaller falls
can add up to about 30%. Today's sectors were used for past years. Not tested on US stocks or Bitcoin.

## Known limitations
- Scans use completed trading days only; today's bar is ignored until after the close.
- Yahoo often blocks profile data, so CAN SLIM "I" (institutional ownership) may show no data.
- The VCP detector is a heuristic. Always confirm on the chart.
- The Shariah list must be re-imported from the SC PDF twice a year (`python -m tradebot shariah list.pdf`). See `data/universe/README.md`.

## Roadmap
- **Phase 2**: AI "world situation" summary of headlines (Claude API, optional), Telegram alerts
  (pivot breakouts, stop hits), sell-rule monitor.
- **Phase 3**: Bursa backtest done; improve the rules on older data and confirm on unseen years.
- **Phase 4** (optional): broker connections: Alpaca paper (US), Luno (BTC), with kill switch & loss limits.

Run tests: `pytest -q`
