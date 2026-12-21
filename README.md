# Kalshi ETH Professional V3.3 — three-class direction clarity and reliability

This V3 build extends the supplied Render V2 website while preserving the supplied V9.4 Python prediction modules. It is a research and simulated-trading system; it does not place live Kalshi orders.

## V3.3 direction clarity changes

- Corrects the directional resolver so a directional class can be the leading bias even when its calibrated probability is below 50%; the remaining probability mass may belong to FLAT rather than the opposite direction.
- NEUTRAL is retained when FLAT is the highest-probability class, when UP/DOWN are within an 8-percentage-point directional gap, or when the three-class probabilities are invalid or unavailable.
- Keeps the directional bias separate from trade authorization: entry timing and existing trade/risk gates can still show WAIT even when the leading bias is UP or DOWN.
- Exposes UP, DOWN and FLAT probabilities, directional gap, and the resolver's explanation in the existing dashboard diagnostics.
- Adds regression tests for sub-50% directional leaders, FLAT leaders, close UP/DOWN probabilities and invalid model outputs.

## V3.2 reliability changes

- Corrects Kalshi binary order-book quote mapping: YES ask is derived from the best NO bid, and NO ask is derived from the best YES bid. Both sides are now included in the normalized order-book payload and downstream settlement/scanner context.
- Adds atomic last-good background model snapshot persistence using Joblib. A recent snapshot (12-hour default maximum age) is restored at backend startup while fresh Binance history and model training continue.
- Snapshot cache location follows `KALSHI_SNAPSHOT_PATH` when set; otherwise it is stored under `KALSHI_DATA_DIR` as `prediction_snapshot.joblib`. A Render persistent disk is required for cache survival across restarts/redeploys.
- Preserves the full 14-day historical training window; startup is accelerated through cache restoration rather than reducing model history or skipping validation.
- Adds order-book regression tests for fixed-point quote derivation and incomplete-side behavior.

## V3.1 accuracy-first changes

- Replaces the directional model's single uncalibrated 80/20 holdout with a purged chronological 60/20/20 fit/calibration/locked-test design. Adjacent partitions are separated by the forecast horizon to reduce overlapping-label leakage.
- Calibrates the binary UP probability on a separate later calibration block (Platt/logistic calibration); the locked test block is not used for fitting or calibration.
- Uses a volatility-aware neutral label band so tiny moves during quiet periods and larger noise during volatile periods are less likely to be mislabeled as meaningful direction.
- Adds holdout log loss, expected calibration error (ECE), reliability bins and fit/calibration/test sample counts to backend diagnostics and the existing dashboard.
- Adds the same horizon embargo between fit, calibration and locked-test blocks in the three-class UP/DOWN/FLAT model.
- Preserves the existing website, authentication, account-scoped paper-trade records, SQLite journals, settlement model, scanner and historical-data storage paths.

## V3.0 retained functionality

- Restores the V9.4 open-contract scanner with YES/NO quotes, a separately trained Kalshi YES settlement probability, estimated fee/slippage-adjusted EV, liquidity and time-to-close gates.
- Persists contemporaneous contract quotes and feature snapshots, then periodically rechecks tracked markets for official Kalshi settlement outcomes.
- Adds chronological settlement-model auto-training after at least 250 labeled settled markets; retraining is checked at a five-minute cadence and only a challenger that passes the original validation/champion comparison is activated. A failed challenger does not replace the incumbent.
- Adds visible Binance/Kalshi/cross-asset/derivatives/news feed health, model diagnostics, settlement validation metrics and settlement-data collection counts.
- Adds 1m, 3m, 5m, 15m and 1h chart aggregation using the original engine indicator routine.
- Adds open-contract market scanner and market-context panels to the website.
- Moves the engine SQLite journals and settlement-model artifact to configurable `KALSHI_DATA_DIR`, so a Render persistent disk can retain them across deploys.
- Preserves existing login, account-scoped website paper-trade records, WebSocket updates and PostgreSQL account database.

## Critical deployment notes for Render

1. Keep the existing frontend and backend services and their current public URLs. Deploy this ZIP's project files to the same GitHub repository, preserving any service-specific settings already working.
2. Set backend `APP_SECRET` to a newly generated random secret of at least 32 characters. Keep it private.
3. Keep `DATABASE_URL` pointed at your existing managed PostgreSQL database. Do not replace it with SQLite for production.
4. Attach a **persistent disk to the backend Render service**, mounted at `/var/data`, and set `KALSHI_DATA_DIR=/var/data`. This retains settlement journals, the trained settlement model artifact, and the last-good prediction snapshot across restarts/redeploys. Without persistent storage, the prediction cache is only best-effort and may be lost.
5. Set `CORS_ORIGINS` to the exact public frontend origin, and set the frontend build variable `NEXT_PUBLIC_API_URL` to the public backend HTTPS URL.
6. Keep `ALLOW_PUBLIC_REGISTRATION=false` during private testing. Keep real-money order placement disabled.
7. Confirm the backend health endpoint, log in, then wait for fresh Binance/Kalshi snapshots. A healthy HTTP service does not by itself prove that all market data sources are live.

## Settings

The backend uses environment variables for scanner/risk assumptions. Defaults are research assumptions, not a claim that they match the current Kalshi fee schedule. Review `MIN_SETTLEMENT_CONFIDENCE`, `MIN_GROSS_EDGE`, `MAX_KALSHI_SPREAD`, `MIN_SECONDS_TO_CLOSE`, `MIN_TOP5_DEPTH`, `TAKER_FEE_RATE`, `MAKER_FEE_RATE`, `LIQUIDITY_ASSUMPTION` and `ESTIMATED_SLIPPAGE` before interpreting EV values.

`SCANNER_MAX_MARKETS` defaults to 20 to bound upstream API calls. The scan is cached per contract; increase cautiously. `AUTO_TRAIN_SETTLEMENT_MODEL=true` enables retraining checks only after the required labeled-settlement count is reached.

## Local development

- Backend: from `backend/`, install `requirements.txt`, set `APP_SECRET`, set `KALSHI_DATA_DIR` to a writable persistent folder, then run `uvicorn main:app --host 0.0.0.0 --port 8000`.
- Frontend: from `frontend/`, run `npm install`, set `NEXT_PUBLIC_API_URL`, then `npm run dev`.
- Full local Docker stack: copy `.env.example` to `.env`, replace all example secrets, then run `docker compose up --build`.

## Startup cache settings

- `SNAPSHOT_MAX_AGE_SECONDS` defaults to `43200` (12 hours). Older snapshots are ignored rather than presented as current.
- `KALSHI_SNAPSHOT_PATH` optionally overrides the snapshot file location; keep it on the same persistent disk as `KALSHI_DATA_DIR`.
- Cached predictions are a temporary startup display/recovery aid, not a substitute for fresh market data. The engine still refreshes the full historical candle set and refits on a new completed candle.

## Validation and limitations

- Directional validation now uses a separate calibration block and a horizon-sized embargo between partitions. The locked test metrics are still historical diagnostics, not a guarantee of live performance.
- The volatility-aware binary label threshold changes which future moves count as UP/DOWN; compare future model versions on the same locked time ranges before judging improvements.

- Backend smoke tests: `cd backend && python -m pytest -q`.
- Live Binance/Kalshi endpoints and third-party RSS/futures feeds require outbound network access and can rate-limit or fail. Missing/stale feeds are displayed as unavailable; they must not be treated as neutral confirmation.
- The settlement probability is not the same thing as Binance ETH directional P(UP). The contract scanner deliberately refuses to substitute one for the other.
- Settlement model calibration needs at least 250 uniquely labeled settled contracts and a chronological fit/calibration/locked-test split. If it has insufficient history or fails validation, it stays disabled and the scanner will not label contracts as trade candidates.
- Directional accuracy, Brier score and expected value must be assessed on genuinely out-of-sample settled outcomes. No accuracy or profitability is guaranteed.
- Paper trading remains simulated only. The web account paper-trade ticket is an account-scoped manual journal; do not interpret it as an exchange fill.
- The source V9.4 `app.py` Streamlit interface is retained as a reference only and is not part of the web runtime.

## Data preservation during upgrade

The V3.3 source archive intentionally excludes the runtime `backend/kalshi_web.db` file so it cannot overwrite a deployment's SQLite account database during a repository update. Keep your existing `DATABASE_URL` and database service unchanged. If you use SQLite rather than PostgreSQL, back up the live database before deployment and keep it on persistent storage; do not replace it with a database file from a ZIP archive.


## V3.4.0-alpha1 — official benchmark feed foundation

This is an incremental backend foundation release, not the completed settlement-first upgrade. It adds:

- Kalshi authenticated WebSocket handshake signing for Ed25519 and RSA PEM keys.
- A read-only subscription to the authenticated `cfbenchmarks_value` channel for `ETHUSD_RTI`.
- Feed schema/instrument/value/timestamp validation, duplicate/out-of-order rejection, stale status, and bounded exponential reconnect backoff.
- A local SQLite journal of official CF Benchmarks observations and a strict `(start, end]` averaging helper for contract windows.
- Feed health in the API snapshot and a safe `unconfigured` state when Render secrets are absent.
- No order-placement code and no fallback that labels Binance spot as official settlement data.

### V3.4 status and limitations

The V3.4 primary prediction has **not** been switched to settlement-first in this alpha release. The current trained settlement model still uses the V3.3 feature set, which includes Binance spot-to-target distance. The new CF Benchmarks collector is an independently validated data foundation only. The next implementation stage must load the exact live KXETH15M contract rules/metadata, prove opening and closing benchmark windows are fully observed or historically retrievable, construct settlement-aligned training labels/features, and validate the new model out of sample. Until that work passes, the existing prediction remains the legacy proxy/directional output and must not be represented as an official settlement prediction.

### Render environment variables

After deploying this alpha backend, add these only to the **backend Render service**:

- `KALSHI_API_KEY_ID`: the API Key ID.
- `KALSHI_PRIVATE_KEY_PEM`: the full PEM private key contents, stored as a secret.
- `CFB_STALE_SECONDS`: optional; defaults to 8.

Do not put either credential in GitHub, the frontend service, screenshots, or chat. Keep the API key read-only if Kalshi offers a scope selection for it; this release performs no trading actions. The app does not report a live feed until it has received and validated a fresh `ETHUSD_RTI` value.

### Validation

Run `cd backend && python -m pytest -q`. Tests cover the existing smoke suite, feed payload validation, Ed25519 signature verification, and exact averaging-window boundary behavior. A passing local test suite does not prove Render credentials, account entitlements, or the live WebSocket connection; verify those from backend health/snapshot diagnostics after deployment.
