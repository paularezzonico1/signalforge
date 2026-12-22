# Finding: a 200 status is not data (Stooq anti-bot wall)

**REAL-WORLD OBSERVATION, 2026-12-22.** This is about live data access, not a
synthetic experiment.

## What happened

At session start, a reachability probe hit Stooq's daily CSV endpoint
(`https://stooq.com/q/d/l/?s=aapl.us&i=d`) and recorded **HTTP 200**, which was read
as "Stooq is reachable." It is not usable. The 200 response body is 796 bytes of
HTML, not CSV:

```
<!DOCTYPE html>...<noscript>This site requires JavaScript to verify your browser.
Please enable JavaScript and reload.</noscript><script>
(async()=>{const c="...",d=4,t="0".repeat(d)... // SHA-256 proof-of-work
```

Stooq is serving a JavaScript **proof-of-work anti-bot challenge** under a success
status code. A plain HTTP client cannot pass it (it requires executing JS to compute
a SHA-256 hash with a difficulty prefix and POST the solution to `/__verify`). A
headless browser would be needed. The same endpoint fetched with `requests` and a
query string returns a 404.

## Why this is on-thesis, not a detour

The entire project argues that data integrity failures hide behind signals that look
fine. This is a live instance at the ingestion boundary: the HTTP status said 200
(success), and only inspecting the payload revealed it was not data. A pipeline that
trusts status codes would have ingested a 796-byte HTML page as if it were a price
history, and every downstream number would be silently wrong.

## What the code does about it

`StooqAdapter._parse` verifies the body is a CSV with the expected header and raises
`StooqError` on anything else, explicitly detecting the "requires JavaScript" /
HTML challenge case rather than parsing it. Retries are limited to transient network
errors (`ConnectionError`, `Timeout`); a 4xx or a challenge page is surfaced
immediately because it will not fix itself. Offline tests cover the CSV happy path,
the "No data" case, and the anti-bot-challenge case
(`tests/ingestion/test_stooq_and_pipeline.py`).

## Honest status of real-data results

There are currently **no real-vendor-data results in this project**, because the
free source is gated behind a wall a scripted client cannot pass today. Everything
measured so far (detector precision/recall, signal degradation) is synthetic, where
ground truth is known exactly. Catching injected defects in synthetic data says
nothing about catching real vendor errors, and the two are never mixed.

## Options (not yet pursued)

- Drive Stooq through a headless browser that solves the proof-of-work.
- Use a different free source for OHLCV (each must be re-verified by payload, not
  status). FRED (macro, free key) and SEC EDGAR (filings, requires a User-Agent) are
  reachable and are the planned next real sources; neither provides equities OHLCV.
- Treat the adapter as validated offline and gate real ingestion behind an explicit
  "I have a working source" switch.
