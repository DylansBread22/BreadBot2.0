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

for db in \
  "$KALSHI_DATA_DIR/cfbenchmarks_observations.sqlite3" \
  "$KALSHI_DATA_DIR/kalshi_eth_history.sqlite3" \
  "$KALSHI_DATA_DIR/kalshi_eth_v7.sqlite3" \
  "$KALSHI_DATA_DIR/kalshi_eth_v8.sqlite3"
do
  litestream restore -if-db-not-exists -if-replica-exists -integrity-check quick \
    -config /etc/litestream.yml "$db"
done

# First-ever deployment: create valid empty SQLite files only after restore
# has had the opportunity to recover any R2 replica.
python - <<'PYINIT'
import os, sqlite3
root = os.environ["KALSHI_DATA_DIR"]
names = (
    "cfbenchmarks_observations.sqlite3",
    "kalshi_eth_history.sqlite3",
    "kalshi_eth_v7.sqlite3",
    "kalshi_eth_v8.sqlite3",
)
for name in names:
    path = os.path.join(root, name)
    conn = sqlite3.connect(path)
    conn.close()
PYINIT

exec litestream replicate -config /etc/litestream.yml -exec "uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}"
