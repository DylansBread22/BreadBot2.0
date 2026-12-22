# Kalshi ETH Professional V3.5 — settlement-first research terminal

V3.5 preserves the V3 web dashboard, account login, paper-trade journal, Binance-based ETH directional model, charting, market scanner, and read-only Kalshi CF Benchmarks connection. It adds a separate settlement-first KXETH15M model that is trained only from official CF Benchmarks ETHUSD_RTI features and official Kalshi YES/NO outcomes.

**Research and paper trading only. This build does not place live Kalshi orders. No model guarantees accuracy or profitability.**

## V3.5 settlement-first changes

- Implements the KXETH15M contract comparison: the simple average of ETHUSD_RTI over the 60 seconds before the market closes is compared with the simple average over the 60 seconds before it opens. YES is the outcome when the closing average is greater than or equal to the opening average.
- Computes the opening benchmark average only from recorded official CF Benchmarks observations in the exact `(open - 60 seconds, open]` interval. A minimum of 45 observations is required; missing or incomplete windows remain unavailable.
- Captures official-only model features: opening average, current ETHUSD_RTI value, return from opening average, realized benchmark volatility, elapsed fraction, and seconds to close. Binance prices are not used as substitutes in this model.
- Stores official feature snapshots separately from the legacy Binance proxy journal. Training selects the captured snapshot nearest 60 seconds before close, within a bounded 0–120-second interval.
- Trains after at least 250 uniquely settled KXETH15M markets with official feature snapshots. Uses chronological fit/calibration/locked-test partitions and a Platt calibration block.
- Activates a model only if it beats a constant-rate baseline on both Brier score and log loss and achieves better-than-chance balanced accuracy. A failed challenger remains disabled; a compatible incumbent is retained.
- The old Binance-feature settlement model is no longer used for Kalshi P(YES), scanner expected value, or trade candidates. The Binance-based directional model remains clearly labeled as a separate ETH directional proxy.
- The scanner returns NO TRADE while official settlement probability is unavailable. It does not substitute ETH P(UP), a YES ask, or an unvalidated legacy model.
- Adds opening-average and return-from-open diagnostics to the existing CF Benchmarks panel.

## Important interpretation

The KXETH15M contract is not simply “will Binance ETH be higher in 15 minutes?” It compares two official CF Benchmarks ETHUSD_RTI one-minute averages: one immediately before opening and one immediately before closing. The exact market rules control. The live dashboard therefore shows separate quantities:

- **ETH directional proxy:** the existing Binance candle model's UP/DOWN/FLAT estimate.
- **Official settlement P(YES):** available only after the official CF-feature model has enough settled training history and passes locked chronological validation.
- **Kalshi YES/NO asks:** executable market quotes, not model forecasts.

A blank official P(YES) is intentional while the model is collecting data, the opening window is incomplete, the feed is stale, or validation has not passed. This is safer than presenting an unrelated probability as a settlement forecast.

## Render deployment and data preservation

1. Keep the existing frontend and backend Render services and their public URLs.
2. Keep the existing `DATABASE_URL` and managed PostgreSQL database unchanged. Do not replace it with the ZIP's local SQLite file.
3. Keep the existing `APP_SECRET`, frontend URL, CORS settings, and account settings unchanged. Do not rotate secrets as part of this code upgrade.
4. Keep the backend persistent disk mounted at `/var/data` and `KALSHI_DATA_DIR=/var/data`. The official CF tick journal, official settlement feature journal, model artifact, and existing model snapshots use persistent storage.
5. Keep `KALSHI_API_KEY_ID` and `KALSHI_PRIVATE_KEY_PEM` configured only in the **backend** Render environment. They are not needed in GitHub or the frontend. Use read-only API permissions; this build has no order-placement feature.
6. Set `AUTO_TRAIN_OFFICIAL_SETTLEMENT_MODEL=true`. Set the legacy `AUTO_TRAIN_SETTLEMENT_MODEL=false` to avoid spending resources on the retired proxy settlement learner. Existing legacy model artifacts are left untouched but are not used for official P(YES).
7. Keep `ALLOW_PUBLIC_REGISTRATION=false` during private testing. Keep the existing database service and persistent disk; do not upload or overwrite runtime database files from this ZIP.
8. Deploy the code to the same GitHub repository and let both Render services rebuild. Do not change service start commands or frontend/backend URLs unless your current deployment already requires it.
9. After deploy, confirm `/health`, sign in, and inspect the CF Benchmarks panel. `LIVE` means fresh official index ticks are arriving; it does not by itself mean the settlement model is trained.

## Official settlement learning lifecycle

- The backend must be running with the authenticated CF Benchmarks feed connected before the relevant KXETH15M opening minute so the full opening average can be recorded.
- The feed must stay live while the market progresses. Incomplete opening windows are rejected rather than reconstructed from Binance.
- Official feature snapshots are stored as the market approaches close. Training uses the snapshot nearest 60 seconds before close, provided it falls within the final 120 seconds.
- Outcomes are taken from Kalshi's official settled market result. At least 250 unique labeled markets are required, with both YES and NO represented in each chronological partition.
- A passing test is historical evidence only. Continue monitoring live calibration, Brier score, log loss, and out-of-sample performance. Do not interpret a model activation as a promise of future accuracy.
- Until this data collection and validation process completes, official settlement probability remains unavailable and scanner candidates remain NO TRADE.

## Existing functionality retained

- Existing Next.js dashboard and responsive styling.
- Existing authentication and account-scoped paper-trade records.
- Existing Binance ETH indicators, directional model, multi-timeframe summaries, charts, regime/flow diagnostics, and support/resistance.
- Existing Kalshi market/order-book connection, YES/NO quote mapping, scanner fee/slippage assumptions, and historical proxy journal (diagnostics only).
- Existing WebSocket updates and Render deployment layout.

## Environment variables

The existing Render environment should be retained. Relevant settings include:

- `KALSHI_API_KEY_ID` — backend Kalshi API key ID.
- `KALSHI_PRIVATE_KEY_PEM` — backend private key PEM contents.
- `KALSHI_DATA_DIR=/var/data` — backend persistent disk mount.
- `AUTO_TRAIN_OFFICIAL_SETTLEMENT_MODEL=true` — enables official model training after the 250-label minimum.
- `AUTO_TRAIN_SETTLEMENT_MODEL=false` — disables the retired Binance-proxy settlement learner.
- `CFB_STALE_SECONDS=8` — maximum accepted age for live official benchmark ticks.
- `SCANNER_CACHE_SECONDS=20` — bounded scanner cache.

Never commit private keys, passwords, API tokens, `.env` files, production database files, or model artifacts to GitHub.

## Local validation

Backend tests:

```bash
cd backend
APP_SECRET=test-secret-that-is-longer-than-32-characters python -m pytest -q
```

Backend local start:

```bash
cd backend
export APP_SECRET='replace-with-a-random-secret-of-at-least-32-characters'
export KALSHI_DATA_DIR='./data'
uvicorn main:app --host 0.0.0.0 --port 8000
```

Frontend local start:

```bash
cd frontend
npm install
NEXT_PUBLIC_API_URL=http://localhost:8000 npm run dev
```

## Known limitations

- The official model cannot be trained immediately from the old V3.4 proxy dataset because those records do not contain the official CF opening-window features required by this settlement rule.
- If the backend starts after a market's opening 60-second window, that market cannot contribute a valid official feature row. The next market must be observed from its opening window onward.
- The first 250 eligible settled markets are a minimum sample threshold, not a guarantee of statistical power. The chronological locked-test and baseline comparison may reject the model, which is intentional.
- Kalshi API availability, feed entitlement, network reliability, market rules, and fee schedules can change. The exact live contract rules remain authoritative.
- Paper trades are local simulated journal entries, not exchange fills. No live trading is enabled.
