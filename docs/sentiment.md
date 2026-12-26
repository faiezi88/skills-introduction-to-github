# Market sentiment

```bash
python -m tradebot sentiment bursa            # or: us
python -m tradebot sentiment bursa --study    # what past surges and "pinned" prices did next
```

Each run saves one report per market and session (`--out FOLDER`, default `.cache/sentiment`) and lists
what changed since the report before. It proposes nothing to buy by itself and never places an order.

## How it works

1. **Collect**, free sources only:

   | Source | Used for |
   |---|---|
   | Yahoo daily prices and volume | unusual moves in every stock in the universe |
   | Alpaca news | US headlines |
   | Google News RSS | Bursa headlines, and Bursa's unusual market activity (UMA) queries |
   | ApeWisdom | Reddit mentions now and 24 hours ago (US) |
   | SEC RSS | US trading suspensions |
   | Google News RSS, Yahoo, GPR index | commodities, geopolitics and world themes (below) |
   | alternative.me | Bitcoin Fear & Greed index (credit it wherever shown) |

   A source that fails is printed as `NOT CHECKED`. Reddit, StockTwits, TradingView and forum pages are not
   scraped, because their rules forbid it. There is no free Bursa social media feed.
2. **Pick** 30 to 40 stocks per market: the strongest leaders, unusual movers, the most discussed, stocks
   Bursa has queried, and pinned prices (below).
3. **Classify**, first match wins:

   | Label | Rule |
   |---|---|
   | FALLING | down 15% in 5 days or 20% in 20 days |
   | HYPE RISK | pinned price, UMA query, SEC suspension, or (without takeover news) three hype signs: sharp rise, 3x volume, low price, loss-making, no results, contract or guidance headline, Reddit mentions doubled |
   | LASTING | quarterly earnings up 25%+ and no loss, RS 80+, 7 of 8 trend checks, at or above the 50-day average, up less than 25% in 5 days and 30% in a month, no 40% fall in 60 sessions |
   | TEMPORARY | sharp rise or burst of headlines that does not meet the LASTING rules |
   | UNCLEAR | everything else |

Risk is never `lower` for a TEMPORARY move, a price under its 50-day average, bad or unchecked news, or a market in a
Correction. Headlines are judged by keywords, so some are misread: open them before relying on a label.

The labels are not backtested, and each report says so. HYPE RISK describes a pattern. It is not evidence that anyone is manipulating the stock.

## Outside forces

`tradebot/sentiment/macro.py` adds what is moving the whole market:

- **Commodities, currency and rates** (Yahoo): each driver is `rising` or `falling` only if its 20-session move is
  unusual for that driver. A stock whose sector moves with it gets a `tailwind` or `headwind` line.
- **Metals** are always listed with their 20 and 60-day moves, so a fall that has paused is still visible.
- **Coming up:** known dates in the next 10 days, from `data/events.csv`. It is filled in by hand for 2027 from the Fed, BLS and
  Bank Negara calendars; dates marked approximate need checking. Add 2028 before December 2027.
- **US to Bursa:** a note after a US chip session of 4% or more either way, unless Bursa has traded since.
- **Geopolitics:** the daily [Geopolitical Risk index](https://www.matteoiacoviello.com/gpr.htm) (Caldara and
  Iacoviello, CC BY, refreshed on Mondays) and headlines on nine themes (`THEMES`), from named news sites only.

None of this changes a stock's label, because the links explain the present and hardly predict the next month.
Weekly correlation with the driver, market move removed, over ten years to December 2026:

| Sector | Driver | First half | Second half | Driver's last month vs sector's next month |
|---|---|---|---|---|
| Bursa plantations | Palm oil | 0.27 | 0.32 | 0.22 |
| Bursa oil and gas | Brent | 0.50 | 0.42 | 0.02 |
| Bursa technology | US chip stocks | 0.35 | 0.40 | 0.10 |
| Bursa construction | US chip stocks | 0.30 | 0.12 | 0.00 |
| Press Metal | Aluminium | 0.19 | 0.36 | 0.07 |
| US energy | Brent | 0.58 | 0.66 | -0.13 |
| US gold miners | Gold | 0.73 | 0.84 | 0.05 |
| US utilities | US 10-year yield | -0.24 | -0.25 | -0.06 |
| US silver miners | Silver | 0.58 | 0.79 | -0.04 |
| US aluminium makers | Aluminium | 0.35 | 0.52 | 0.01 |
| US cybersecurity | CIBR fund, which holds them | 0.36 | 0.73 | -0.02 |
| LGMS (since 2022) | CIBR fund | 0.18 | 0.26 | -0.08 |
| Malaysia Smelting | Copper, as tin has no free price | 0.22 | 0.32 | 0.02 |

Bursa banks and the US 10-year yield also showed 0.21 for the next month, but only in the first half. With 23 links tested,
this and the palm oil figure may be luck. The sectors use hand-picked stocks that still trade today.

Left out because the link was weak or changed sign: gloves, banks, airlines and steel on Bursa, and US airlines and defence.
Plantations and construction use a named list of companies, because Yahoo's industry groups are too wide.

## What was tested (Yahoo prices, December 2024 to December 2026)

- **Chasing surges:** after a jump of 15%+ in 5 days on 3x volume, the median stock was 1% lower 20 sessions
  later in both markets. After 60 sessions it was 5% lower on Bursa and 5% higher in the US.
- **Pinned prices (Bursa):** 1%+ of all shares traded daily for 50 days while daily moves stay under 2%.
  Counting only collapses before December 2026, 9.6% of these checks were followed by a fall of 45%+ in 3 days
  within 60 sessions, against 0.5% for other liquid stocks. That is 4 of just 18 stocks.

Limits: delisted stocks are missing, today's share counts are used for the past, costs are left out, and the pinned
pattern was noticed after seeing the December 2026 collapses. The labels as a whole have **not** been backtested,
because free sources have no headline or Reddit history for Bursa. The headline rules are keyword matches and
can misread a story, so open the link before you act.
