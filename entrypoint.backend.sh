#!/bin/sh
set -eu

: "${R2_ACCOUNT_ID:?Set R2_ACCOUNT_ID in the Render backend environment}"
: "${R2_BUCKET:?Set R2_BUCKET in the Render backend environment}"
: "${R2_ACCESS_KEY_ID:?Set R2_ACCESS_KEY_ID in the Render backend environment}"
: "${R2_SECRET_ACCESS_KEY:?Set R2_SECRET_ACCESS_KEY in the Render backend environment}"
: "${R2_ENDPOINT_URL:?Set R2_ENDPOINT_URL in the Render backend environment}"

export KALSHI_DATA_DIR="${KALSHI_DATA_DIR:-/var/data}"
mkdir -p "$KALSHI_DATA_DIR"
export CFB_OBSERVATIONS_DB="$KALSHI_DATA_DIR/cfbenchmarks_observations.sqlite3"
export KALSHI_HISTORY_DB="$KALSHI_DATA_DIR/kalshi_eth_history.sqlite3"
export KALSHI_OFFICIAL_MODEL_PATH="$KALSHI_DATA_DIR/official_settlement_model.joblib"
export KALSHI_SNAPSHOT_PATH="$KALSHI_DATA_DIR/prediction_snapshot.joblib"

# Restore/check databases independently. Damaged optional replicas are isolated;
# the official settled-market history database must pass before API startup.
python /app/recovery_bootstrap.py

exec litestream replicate -config "$KALSHI_DATA_DIR/litestream.runtime.json" \
  -exec "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"
