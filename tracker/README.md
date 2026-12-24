# Trade tracker app

`index.html` is a private claude.ai page with its own database. The bot fills it once per market
per day; you record decisions and trades in it. **This repository is public, so exported app data
must stay in `.cache/` (git-ignored) and must never be committed.** Nothing here places an order.

| Collection | Written by | Holds |
|---|---|---|
| `trades`, `decisions`, `settings` | you, in the app | journal, Buy/Watch/Skip with reasons, capital and risk |
| `latest` | bot | `overview`, `bursa`, `us`, `btc`: the newest scan |
| `stocks` | bot | one document per stock you decided on or traded |
| `days` | bot | one short record of proposals per market and session |

## Daily run (MARKET is `bursa` or `us`)

1. `pip install -r requirements.txt`; empty `.cache/tracker/state` and `.cache/tracker/out`.
2. List each of the six collections with the artifact database tool (`db_list`, `limit` 1000,
   `as_file` true, following `nextCursor`) and save each as `.cache/tracker/state/<collection>.json`.
   A collection that returns no documents needs no file. If any call fails, stop.
3. `python -m tradebot daily MARKET --state .cache/tracker/state --out .cache/tracker/out`
4. Send the entries of `out/manifest.json` to `db_write_files`, at most 50 files a call.
   Never write to `trades`, `decisions` or `settings`. On a version conflict, start again from step 2, once.
