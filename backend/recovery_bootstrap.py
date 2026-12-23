#!/usr/bin/env python3
"""Conservative Litestream recovery: never accept a missing history replica as an empty DB."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get("KALSHI_DATA_DIR", "/var/data"))
LITESTREAM_BIN = os.environ.get("LITESTREAM_BIN", "litestream")

R2_BUCKET = os.environ["R2_BUCKET"]
R2_ENDPOINT_URL = os.environ["R2_ENDPOINT_URL"]
R2_ACCESS_KEY_ID = os.environ["R2_ACCESS_KEY_ID"]
R2_SECRET_ACCESS_KEY = os.environ["R2_SECRET_ACCESS_KEY"]

DATABASES = [
    ("cfbenchmarks_observations.sqlite3", "kalshi-eth/sqlite/cfbenchmarks_observations.sqlite3", False),
    ("kalshi_eth_history.sqlite3", "kalshi-eth/sqlite/kalshi_eth_history.sqlite3", True),
    ("kalshi_eth_v7.sqlite3", "kalshi-eth/sqlite/kalshi_eth_v7.sqlite3", False),
    ("kalshi_eth_v8.sqlite3", "kalshi-eth/sqlite/kalshi_eth_v8.sqlite3", False),
]

def replica_config(db_path: Path, remote_path: str) -> dict:
    return {
        "path": str(db_path),
        "replica": {
            "type": "s3",
            "bucket": R2_BUCKET,
            "path": remote_path,
            "endpoint": R2_ENDPOINT_URL,
            "region": "auto",
            "access-key-id": R2_ACCESS_KEY_ID,
            "secret-access-key": R2_SECRET_ACCESS_KEY,
        },
    }

def write_config(path: Path, entries: list[dict]) -> None:
    # JSON is valid YAML and avoids adding a YAML package dependency.
    path.write_text(json.dumps({
        "sync-interval": "1s",
        "snapshot": {"interval": "1h", "retention": "168h"},
        "dbs": entries,
    }), encoding="utf-8")

def integrity_check(path: Path) -> tuple[bool, str]:
    try:
        with sqlite3.connect(str(path), timeout=10) as conn:
            row = conn.execute("PRAGMA quick_check").fetchone()
            if not row or row[0] != "ok":
                return False, str(row[0] if row else "quick_check returned no result")
            return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

def history_schema_check(path: Path) -> tuple[bool, str]:
    """Require the core outcome tables; an empty SQLite file is not valid history."""
    try:
        with sqlite3.connect(str(path), timeout=10) as conn:
            names = {
                row[0] for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            required = {"market_outcomes", "official_settlement_snapshots"}
            missing = sorted(required - names)
            if missing:
                return False, "missing required history tables: " + ", ".join(missing)
            count = conn.execute("SELECT COUNT(*) FROM market_outcomes").fetchone()[0]
            if count < 1:
                return False, "market_outcomes contains no settled-market records"
            return True, f"schema valid; market_outcomes rows={count}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"

def quarantine_local_files(db_path: Path) -> str | None:
    present = [Path(str(db_path) + suffix) for suffix in ("", "-wal", "-shm")]
    present = [p for p in present if p.exists()]
    if not present:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = DATA_DIR / "recovery-quarantine" / stamp
    target.mkdir(parents=True, exist_ok=True)
    for source in present:
        shutil.move(str(source), str(target / source.name))
    return str(target)

def restore_database(name: str, remote_path: str, critical: bool) -> tuple[bool, dict]:
    db_path = DATA_DIR / name
    config_path = DATA_DIR / f".restore-{name}.json"

    if db_path.exists():
        ok, detail = integrity_check(db_path)
        if ok and critical:
            ok, detail = history_schema_check(db_path)
        if ok:
            print(f"[recovery] KEEP local {name}: {detail}", flush=True)
            return True, {"database": name, "status": "local_valid", "detail": detail}
        print(f"[recovery] Local {name} rejected: {detail}", flush=True)
        quarantine_local_files(db_path)

    write_config(config_path, [replica_config(db_path, remote_path)])
    # Deliberately omit -if-replica-exists. A missing replica must be distinguishable
    # from a successful restore, especially for the critical settled-history DB.
    command = [
        LITESTREAM_BIN, "restore", "-if-db-not-exists",
        "-integrity-check", "quick", "-config", str(config_path), str(db_path),
    ]
    print(f"[recovery] Restoring {name} from its existing R2 replica...", flush=True)
    result = subprocess.run(
        command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    if result.stdout:
        print(result.stdout.rstrip(), flush=True)

    ok = result.returncode == 0 and db_path.exists()
    detail = f"litestream restore exit={result.returncode}"
    if ok:
        ok, detail = integrity_check(db_path)
    if ok and critical:
        ok, detail = history_schema_check(db_path)

    if ok:
        print(f"[recovery] RESTORED/VERIFIED {name}: {detail}", flush=True)
        return True, {"database": name, "status": "restored_valid", "detail": detail}

    quarantine = quarantine_local_files(db_path)
    message = (
        f"restore/validation failed for {name}; local partial files quarantined at "
        f"{quarantine or 'none'}; original R2 objects were not modified. "
        f"{detail}. Litestream output: {result.stdout[-1200:]}"
    )
    if critical:
        print(f"[recovery] FATAL: {message}", file=sys.stderr, flush=True)
        raise SystemExit(20)

    # Optional DB: create a local compatibility DB, but do not add it to Litestream
    # replication. This prevents an empty local DB from replacing the R2 replica.
    with sqlite3.connect(str(db_path)):
        pass
    print(f"[recovery] DEGRADED: {message}", file=sys.stderr, flush=True)
    return False, {"database": name, "status": "isolated", "detail": message}

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    active, statuses = [], []
    for name, remote_path, critical in DATABASES:
        enabled, status = restore_database(name, remote_path, critical)
        statuses.append(status)
        if enabled:
            active.append(replica_config(DATA_DIR / name, remote_path))

    if not any(Path(item["path"]).name == "kalshi_eth_history.sqlite3" for item in active):
        raise SystemExit("Critical settled-market history is not verified; refusing startup.")

    runtime = DATA_DIR / "litestream.runtime.json"
    write_config(runtime, active)
    (DATA_DIR / "recovery_status.json").write_text(json.dumps({
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "active_replicas": [Path(item["path"]).name for item in active],
        "databases": statuses,
    }, indent=2), encoding="utf-8")

    print(
        "[recovery] Ready. Active replicas: "
        + ", ".join(Path(item["path"]).name for item in active),
        flush=True,
    )
    isolated = [item["database"] for item in statuses if item["status"] == "isolated"]
    if isolated:
        print(
            "[recovery] WARNING: local-only databases: "
            + ", ".join(isolated)
            + ". Their original R2 objects were left untouched.",
            flush=True,
        )

if __name__ == "__main__":
    main()
