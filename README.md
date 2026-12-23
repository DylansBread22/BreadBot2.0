# Kalshi ETH Professional V3.6.2 — Kalshi-first settlement terminal

V3.6.2 preserves the V3.6.1 prediction logic and V3 web dashboard, account login, paper-trade journal, Binance-based ETH directional model, charting, market scanner, and read-only Kalshi CF Benchmarks connection. It adds a separate settlement-first KXETH15M model that is trained only from official CF Benchmarks ETHUSD_RTI features and official Kalshi YES/NO outcomes.

**Research and paper trading only. This build does not place live Kalshi orders. No model guarantees accuracy or profitability.**

## V3.6.2 Kalshi-first primary prediction

- Implements the KXETH15M contract comparison: the simple average of ETHUSD_RTI over the 60 seconds before the market closes is compared with the simple average over the 60 seconds before it opens. YES is the outcome when the closing average is greater than or equal to the opening average.
- Computes the opening benchmark average only from recorded official CF Benchmarks observations in the exact `(open - 60 seconds, open]` interval. A minimum of 45 observations is required; missing or incomplete windows remain unavailable.
- Captures official-only model features: opening average, current ETHUSD_RTI value, return from opening average, realized benchmark volatility, elapsed fraction, and seconds to close. Binance prices are not used as substitutes in this model.
- Stores official feature snapshots separately from the legacy Binance proxy journal. Training selects the captured snapshot nearest 60 seconds before close, within a bounded 0–120-second interval.
- Trains after at least 250 uniquely settled KXETH15M markets with official feature snapshots. Uses chronological fit/calibration/locked-test partitions and a Platt calibration block.
- Activates a model only if it beats a constant-rate baseline on both Brier score and log loss and achieves better-than-chance balanced accuracy. A failed challenger remains disabled; a compatible incumbent is retained.
- The old Binance-feature settlement model is no longer used for Kalshi P(YES), scanner expected value, or trade candidates. The Binance-based directional model remains clearly labeled as a separate ETH directional proxy.
- The scanner returns NO TRADE while official settlement probability is unavailable. It does not substitute ETH P(UP), a YES ask, or an unvalidated legacy model.
- Adds opening-average and return-from-open diagnostics to the existing CF Benchmarks panel.

 
- The headline prediction is now a Kalshi contract settlement call: YES, NO, or WAIT.
- The headline YES/NO probability comes only from the validated official CF Benchmarks settlement model.
- Before that model passes the 250-market minimum and chronological validation, the headline deliberately displays WAIT / collecting data. Binance probabilities are never substituted.
- Binance UP/DOWN/FLAT, technical indicators, and multi-timeframe readings remain visible as secondary supporting/challenge signals. They can contribute to a conservative trade gate but cannot overwrite the primary YES/NO settlement call.
- The dashboard labels Binance probabilities as Binance proxy values and separates them from official Kalshi settlement P(YES)/P(NO).

## Important interpretation

The KXETH15M contract is not simply “will Binance ETH be higher in 15 minutes?” It compares two official CF Benchmarks ETHUSD_RTI one-minute averages: one immediately before opening and one immediately before closing. The exact market rules control. The live dashboard therefore shows separate quantities:

- **Primary Kalshi settlement prediction:** YES/NO from the validated official CF Benchmarks settlement model, or WAIT while unavailable.
- **ETH directional proxy:** the existing Binance candle model's UP/DOWN/FLAT estimate, shown only as supporting context.
- **Official settlement P(YES):** available only after the official CF-feature model has enough settled training history and passes locked chronological validation.
- **Kalshi YES/NO asks:** executable market quotes, not model forecasts.

A blank official P(YES) is intentional while the model is collecting data, the opening window is incomplete, the feed is stale, or validation has not passed. This is safer than presenting an unrelated probability as a settlement forecast.

## Render deployment and durable storage (V3.6)

V3.6 uses Cloudflare R2 + Litestream because Render free web services do not provide a persistent disk. The application keeps its SQLite journals in `/var/data`; Litestream restores missing databases from R2 before Uvicorn starts and continuously replicates changes. SQLite replication is near-real-time, so an abrupt infrastructure failure can still lose the small amount of data written since the last successful sync.

**Important free-Render limitation:** durable storage does not keep the collector running. Render free web services spin down after 15 minutes without inbound traffic, and the CF Benchmarks opening window must be observed live. If the backend is asleep during a market's opening minute, that market is correctly excluded from the official training set. Keep the backend receiving inbound traffic while collecting, or move to an always-on compute option if uninterrupted collection becomes necessary. Render includes 750 free instance hours per workspace per month, so keeping one service awake continuously uses nearly all of that allowance.

### One-time Cloudflare setup

1. In Cloudflare, open **R2 Object Storage** and create a private bucket (for example `kalshi-eth-data`).
2. Create an R2 API token restricted to that bucket with **Object Read & Write** permissions.
3. Save the Account ID, bucket name, Access Key ID, and Secret Access Key. The secret is shown only once.

### Render backend environment

Keep your existing `DATABASE_URL`, `APP_SECRET`, CORS/frontend settings, Kalshi API credentials, and Discord settings unchanged. Add these four variables to the **backend** service only:

- `R2_ACCOUNT_ID` — Cloudflare account ID.
- `R2_BUCKET` — exact bucket name created above.
- `R2_ACCESS_KEY_ID` — R2 Access Key ID.
- `R2_SECRET_ACCESS_KEY` — R2 Secret Access Key.

Keep or set:

- `KALSHI_DATA_DIR=/var/data`
- `AUTO_TRAIN_OFFICIAL_SETTLEMENT_MODEL=true`
- `AUTO_TRAIN_SETTLEMENT_MODEL=false`
- `CFB_STALE_SECONDS=8`

The container entrypoint fixes the official CF tick DB, official settlement history DB, official model artifact, and prediction snapshot paths under `/var/data`. The recovery bootstrap builds a Litestream config containing only databases that restored and passed integrity checks. The official settlement model and prediction snapshot are also copied to R2 as separate artifacts.

### Deploy safely

1. Create the R2 bucket and token first.
2. Add the four R2 variables to the Render **backend** environment. Never put these credentials in GitHub, frontend variables, or screenshots.
3. Push this V3.6 ZIP's contents to the same GitHub repository used by the backend. Preserve the existing frontend service and its settings.
4. Confirm the backend is configured to build from `Dockerfile.backend` at the repository root. The Dockerfile now starts Litestream as the supervisor for Uvicorn; do not override the start command with a direct `uvicorn` command.
5. Deploy the backend. Confirm `/health` and sign-in work, then check the dashboard's CF Benchmarks panel for fresh ticks and the settlement counter increasing from `0/250`.
6. Do not remove the R2 bucket or rotate its credentials without updating Render.

### Recovery behavior (V3.6.2)

The backend now restores and integrity-checks the four SQLite databases independently before starting the API:

- `kalshi_eth_history.sqlite3` is critical because it contains settled-market outcomes and official settlement feature snapshots. If it cannot be restored and pass SQLite's quick integrity check, startup stops. The backend will not silently replace this history with an empty database.
- `cfbenchmarks_observations.sqlite3`, `kalshi_eth_v7.sqlite3`, and `kalshi_eth_v8.sqlite3` are handled independently. If one of these optional replicas fails to restore or fails integrity checking, any partial local file is moved into `/var/data/recovery-quarantine/`, a local compatibility database is created, and that database is excluded from the active Litestream replication configuration.
- Excluding a failed optional database is deliberate: its original R2 objects are not deleted, rewritten, or replaced by an empty database. An isolated database is local-only and is not durable on Render's free tier until its R2 replica is repaired and replication is re-enabled.
- A status record is written to `/var/data/recovery_status.json`, and Render logs identify restored, verified, or isolated databases.
- If R2 credentials or connectivity prevent the critical history database from being restored, the service remains stopped rather than starting with apparently empty training history.

The official model artifact is still restored separately from R2 when absent locally. Do not delete or rename R2 objects or local database files as a recovery test. After deployment, verify `/health`, then inspect the Render startup logs for `RESTORED/VERIFIED` and the active replica list. If the CF observations replica is isolated, the app may start and collect new official ticks locally, but those new ticks will not persist across a Render restart until the replica is repaired.

### Free-tier note

Cloudflare R2 has a free monthly allowance, but usage can exceed it. Check the R2 usage/billing page periodically. Litestream's one-second sync interval minimizes the usual data-loss window but does not guarantee zero loss during an abrupt crash.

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
- `KALSHI_DATA_DIR=/var/data` — shared application data directory, replicated to R2 by Litestream.
- `AUTO_TRAIN_OFFICIAL_SETTLEMENT_MODEL=true` — enables official model training after the 250-label minimum.
- `R2_ACCOUNT_ID`, `R2_BUCKET`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, `R2_ENDPOINT_URL` — private Cloudflare R2 backup settings for the backend. Set the endpoint to `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`.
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
