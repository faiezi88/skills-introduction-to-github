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
   | alternative.me | Bitcoin Fear & Greed index (credit it wherever shown) |

   A source that fails is printed as `NOT CHECKED`. Reddit, StockTwits, TradingView and forum pages are not
   scraped, because their rules forbid it. There is no free Bursa social media feed.
2. **Pick** 30 to 40 stocks per market: the strongest leaders, unusual movers, the most discussed, stocks
   Bursa has queried, and pinned prices (below).
3. **Classify**, first match wins:

   | Label | Rule |
   |---|---|
   | FALLING | down 15% in 5 days or 20% in 20 days |
   | HYPE RISK | pinned price, UMA query, SEC suspension, or (without takeover news) three hype signs: sharp rise, 3x volume, low price, loss-making, no business news, Reddit mentions doubled |
   | LASTING | quarterly earnings up 25%+, RS 80+, 7 of 8 trend checks, no 40% fall in 60 sessions |
   | TEMPORARY | sharp rise or burst of headlines without that support |
   | UNCLEAR | everything else |

HYPE RISK describes a pattern. It is not evidence that anyone is manipulating the stock.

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
