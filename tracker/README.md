# Trade tracker app

`index.html` is a private claude.ai page with its own database. The bot fills it once per market
per day; you record decisions and trades in it. **This repository is public, so exported app data
must stay in `.cache/` (git-ignored) and must never be committed.** Nothing here places an order.

| Collection | Written by | Holds |
|---|---|---|
| `trades`, `decisions`, `settings` | you, in the app | journal, Buy/Watch/Skip with reasons, capital, risk per trade and portfolio limits |
| `latest` | bot | `overview`, `bursa`, `us`, `btc`: the newest scan; `risk`: each account's peak and pause, sectors, limits; `charts-MARKET-N`: chart reading of the stocks that pass but are not among the best 40; `study-MARKET-N`: analysis, chart and prediction of each listed stock; `predictions-MARKET`: how past predictions did; `winners-MARKET`: stocks that look like past big winners did |
| `stocks` | bot | one document per stock you decided on or traded |
| `days` | bot | one short record of proposals per market and session, with the chart reading of every listed stock (written once, never recalculated) |

## Daily run (MARKET is `bursa` or `us`)

1. `pip install -r requirements.txt`; empty `.cache/tracker/state` and `.cache/tracker/out`.
2. List each of the six collections with the artifact database tool (`db_list`, `limit` 1000,
   `as_file` true, following `nextCursor`) and save each as `.cache/tracker/state/<collection>.json`.
   A collection that returns no documents needs no file. If any call fails, stop.
3. `python -m tradebot daily MARKET --state .cache/tracker/state --out .cache/tracker/out`
4. Send the entries of `out/manifest.json` to `db_write_files`, at most 50 files a call.
   Never write to `trades`, `decisions` or `settings`. On a version conflict, start again from step 2, once.
5. Only after step 4 succeeded: `python -m tradebot alert --out .cache/tracker/out --chat-file FILE`,
   where FILE is the private chat file. It sends one phone message per run, also on a quiet day: any alerts first,
   then the summary (more than one message only when they don't fit). Run it once, or the message arrives twice.
   If it prints `Alert NOT sent`, put the run's `PHONE ALERT` lines in the daily message instead.

6. `python -m tradebot study MARKET --state .cache/tracker/state --out .cache/tracker/out --folder FOLDER`, where FOLDER is
   the private prediction record (`/mnt/project-files/forecast/`). It scores the predictions that are due, analyses each
   listed stock, saves the new predictions and takes about 20 seconds. Then send `out/study/manifest.json` to
   `db_write_files` as in step 4. A failure here changes nothing above it. Running it again saves nothing twice.

## Predictions

`calls.jsonl` and `results.jsonl` in the private folder are the record. Only the bot adds lines; never edit or delete one,
because a prediction that can be changed afterwards proves nothing. A second line with the same id is ignored.
`python -m tradebot forecast --folder FOLDER` prints how they did against the simple guess, the lessons per sign and the
largest surprises. `lessons.md` in the same folder holds the news behind those surprises, added by the weekly review.
Nothing in the rules changes before 50 finished predictions over at least 8 separate periods, and then only if the owner says so.

## Chart readings

`reading` in each proposal, followed stock and Bitcoin holds the chart pattern, candles and warnings as remarks; they
change nothing else. `shape` and `candle` describe an unfinished shape and the latest candle; they are not logged or scored. `python -m tradebot readings --state .cache/tracker/state` (needs `days.json`) compares readings that
are at least 20 sessions old with the other stocks listed the same day.

## Portfolio limits

The Journal shows total risk, sectors and the fall from the peak for each account, and buys over a limit get a
warning with the largest size that fits. They only warn. Total risk and sectors follow your trades at once; the peak
and the 30-day pause are worked out by the daily run (`latest/risk`). Change the limits under "Capital and risk".

## Today page and Ask bar

The radar shows the listed stocks by distance from their buy point (`radar()`); nothing new is calculated or saved for it.
The Ask bar opens stocks and pages by name, and sends other questions to Claude with the owner's holdings, decisions,
account values, limits, the latest scan and headlines (`pack()`). Its tools read, open pages, and can open
a filled-in Watch form that the owner saves or cancels. `search_web` is a second, separate call to Claude with `webSearch`: it gets only
the search question, never `pack()`, Claude is told to keep the
owner out of it, and `leaks()` refuses the common ways it could slip in (not every one). It uses the `sample` capability (the owner's Claude plan; declare it as `{webSearch: true}`),
`tts` to read aloud and `dictation` for the microphone; each control hides itself where its capability is missing.
The market clock uses `HOL`, a copy of `data/holidays.csv`: update both each year.

## Winners page

`winners.json` and `winners-list.json` hold the study of every stock that doubled within a year. They are static files
beside the page: publish all three together, and keep them when only `index.html` changes. The daily run refreshes only
the look-alike list (`tradebot/winners.py`). It is a list to study, never a buy signal, and it changes no proposal.

## Guide and desktop app

The Guide tab explains the rules for screening, entering, sizing, holding and selling, and the test results. It is
written by hand in `guide()`: when a rule, limit or backtest result changes in the bot, change it there and publish.

The page declares the `db`, `desktop`, `sample`, `tts` and `dictation` capabilities. `desktop` lets the owner install it from the Claude desktop
app with its own window and icon. A new declaration replaces the old one, so always send all of them, with the `db` rules.

## Check during trading hours (MARKET is `bursa` or `us`)

1. `pip install -r requirements.txt`; empty `.cache/tracker/state`.
2. Export `trades`, `decisions`, `stocks` and `latest` as in step 2 of the daily run. If any call fails, stop.
3. `python -m tradebot check MARKET --state .cache/tracker/state --sent SENT --chat-file FILE`, where SENT is a
   private file that remembers today's alerts. Without `--chat-file` it only shows the result.

It writes nothing to the app. It looks at the stops, targets and buy points of the stocks you follow, reached or near, and at the bot's
buy setups whose volume already beats 1.4x a normal full day. Market direction is only judged after the close.
It also says so when a stock you hold has no price from today although the market is open or the price source
failed. A stop or buy point alerts once a day here, and the daily run then says whether the close confirmed it. A heads-up
or a reached target is not repeated here for five days.

## Phone messages

A free Telegram bot of your own sends one message after every close (`tradebot/outlook.py`): the index and Bitcoin, the
stocks you hold, the top five of the screen with a TradingView link each, the next session, market holidays
(`data/holidays.csv`) and events (`data/events.csv`) of the coming week, and the index's 50-day average. When
`tradebot/forecast.py` can give odds for the index, they are added. After a market holiday it is a single line. Both
calendars cover 2027 only; Bursa's days follow the public holidays and in-lieu days and can still change.

The message opens with alerts when, since the last run:

- a stock you hold (real or paper) closed at or below its stop;
- a stock you hold without a stop closed 8% or more below your cost;
- a stock you hold has no price for the session, so its stop could not be checked;
- a stock you follow had a share split or bonus issue;
- a stock you marked Buy or Watch closed at or above its buy point;
- a stock you hold closed at or above its target, or 20% above your cost when it has none;
- a stock came within 2% (at least one price step on Bursa) of one of these levels: its stop (or the 8% loss limit), its target, or your buy point (`NEAR` in
  `tradebot/alerts.py`). This is only a heads-up;
- a `BUY SETUP` from the previous session closed above its buy point on at least 1.4x normal volume,
  unless that market is in a correction;
- the KLCI, S&P 500, Nasdaq or Bitcoin changed direction.

Each level alerts once, and can alert again after the price has moved 3% back (5% for a heads-up). Prices are closing prices
from the free, delayed feeds, so these alerts come after the close. Neither they nor the check during trading
hours replace a stop order at your broker.

**Splits and bonus issues.** The daily run saves the ones Yahoo lists in each stock's document (`splits`). The bot and
the app then restate your older trades, stops and buy points in today's shares; the entries themselves never change. A stop
or target you changed on or after the split date (`stopAt`, `targetAt`) is left alone. A `target` of 0 means you removed it. A trade written down after the split (`loggedAt`) may
already be in new shares: its price against that day's close decides, and its id is then in the split's `skip` list. Dates
are the market's own (`day`), so a US buy after midnight in Malaysia belongs to the session before. A fall of 25%
or more in one day may be one that Yahoo has not listed yet, so that alert says to check first. Rights issues and
spin-offs are not handled. For a late entry and a small bonus issue (1.10 or less), a purchase 3% to 5% away from that
day's close can be misread, so check the quantity and price shown. After a split, part shares are rounded down, also for
fractional US shares.

**Fees.** Left blank, a trade's fees are estimated from Moomoo Malaysia's price list, minimums included (Bitcoin: Luno's
0.6%). They use the same formulas as the backtests, so change both together.

The bot token is a secret: it is read from the environment variable `TELEGRAM_BOT_TOKEN` and must never be
committed to this public repository. Messages hold the stock, price and level, never quantities or account
values.

`tradebot/links.py` makes the TradingView links from `data/universe/tradingview.csv`. After the stock lists change, rebuild
it with `python -m tradebot universe --links`.

Set-up, once: create a bot with [@BotFather](https://t.me/BotFather), save its token as `TELEGRAM_BOT_TOKEN`,
send the bot any message, then run `python -m tradebot alert --find-chat --chat-file FILE` and
`python -m tradebot alert --test --chat-file FILE`.
