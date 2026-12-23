#!/usr/bin/env python3
"""Restore SQLite replicas independently without overwriting R2 history."""
from __future__ import annotations
import json, os, shutil, sqlite3, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(os.environ.get('KALSHI_DATA_DIR', '/var/data'))
LITESTREAM_BIN = os.environ.get('LITESTREAM_BIN', 'litestream')
R2_BUCKET = os.environ['R2_BUCKET']
R2_ENDPOINT_URL = os.environ['R2_ENDPOINT_URL']
R2_ACCESS_KEY_ID = os.environ['R2_ACCESS_KEY_ID']
R2_SECRET_ACCESS_KEY = os.environ['R2_SECRET_ACCESS_KEY']
DATABASES = [
    ('cfbenchmarks_observations.sqlite3', 'kalshi-eth/sqlite/cfbenchmarks_observations.sqlite3', False),
    ('kalshi_eth_history.sqlite3', 'kalshi-eth/sqlite/kalshi_eth_history.sqlite3', True),
    ('kalshi_eth_v7.sqlite3', 'kalshi-eth/sqlite/kalshi_eth_v7.sqlite3', False),
    ('kalshi_eth_v8.sqlite3', 'kalshi-eth/sqlite/kalshi_eth_v8.sqlite3', False),
]

def replica_config(db_path: Path, remote_path: str) -> dict:
    return {'path': str(db_path), 'replica': {
        'type': 's3', 'bucket': R2_BUCKET, 'path': remote_path,
        'endpoint': R2_ENDPOINT_URL, 'region': 'auto',
        'access-key-id': R2_ACCESS_KEY_ID, 'secret-access-key': R2_SECRET_ACCESS_KEY}}

def write_config(path: Path, entries: list[dict]) -> None:
    # JSON is valid YAML, so no YAML dependency is required in the image.
    path.write_text(json.dumps({'sync-interval': '1s',
        'snapshot': {'interval': '1h', 'retention': '168h'}, 'dbs': entries}), encoding='utf-8')

def integrity_check(path: Path) -> tuple[bool, str]:
    try:
        with sqlite3.connect(str(path), timeout=10) as conn:
            result = conn.execute('PRAGMA quick_check').fetchone()
        if result and result[0] == 'ok': return True, 'ok'
        return False, str(result[0] if result else 'no result')
    except Exception as exc:
        return False, f'{type(exc).__name__}: {exc}'

def quarantine_local_files(db_path: Path) -> Path | None:
    present = [Path(str(db_path) + suffix) for suffix in ('', '-wal', '-shm')]
    present = [p for p in present if p.exists()]
    if not present: return None
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = DATA_DIR / 'recovery-quarantine' / stamp
    target.mkdir(parents=True, exist_ok=True)
    for source in present: shutil.move(str(source), str(target / source.name))
    return target

def restore_database(name: str, remote_path: str, critical: bool) -> tuple[bool, dict]:
    db_path = DATA_DIR / name
    config_path = DATA_DIR / f'.restore-{name}.json'
    if db_path.exists():
        ok, detail = integrity_check(db_path)
        if ok:
            print(f'[recovery] KEEP local {name}: integrity check passed', flush=True)
            return True, {'database': name, 'status': 'local_valid'}
        print(f'[recovery] Local {name} failed integrity check: {detail}', flush=True)
        quarantine_local_files(db_path)
    write_config(config_path, [replica_config(db_path, remote_path)])
    command = [LITESTREAM_BIN, 'restore', '-if-db-not-exists', '-if-replica-exists',
        '-integrity-check', 'quick', '-config', str(config_path), str(db_path)]
    print(f'[recovery] Restoring {name} from its existing R2 replica...', flush=True)
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.stdout: print(result.stdout.rstrip(), flush=True)
    ok, detail = result.returncode == 0, f'litestream restore exited {result.returncode}: {result.stdout[-1500:]}'
    if ok and db_path.exists(): ok, detail = integrity_check(db_path)
    elif ok:
        # No replica exists: Litestream's -if-replica-exists permits a new DB.
        with sqlite3.connect(str(db_path)): pass
        ok, detail = integrity_check(db_path)
    if ok:
        print(f'[recovery] RESTORED/VERIFIED {name}', flush=True)
        return True, {'database': name, 'status': 'restored_or_new', 'output': result.stdout[-2000:]}
    quarantine = quarantine_local_files(db_path)
    where = str(quarantine) if quarantine else 'none'
    message = (f'restore/integrity check failed for {name}; local partial files quarantined at '
        f'{where}; original R2 objects were not modified. Detail: {detail}')
    if critical:
        print(f'[recovery] FATAL: {message}', file=sys.stderr, flush=True)
        raise SystemExit(20)
    print(f'[recovery] DEGRADED: {message}', file=sys.stderr, flush=True)
    # Local compatibility DB only; exclude it from Litestream so the damaged
    # remote replica is never replaced by this empty file.
    with sqlite3.connect(str(db_path)): pass
    return False, {'database': name, 'status': 'isolated', 'detail': message}

def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    active, statuses = [], []
    for name, remote_path, critical in DATABASES:
        enabled, status = restore_database(name, remote_path, critical)
        statuses.append(status)
        if enabled: active.append(replica_config(DATA_DIR / name, remote_path))
    if not any(Path(item['path']).name == 'kalshi_eth_history.sqlite3' for item in active):
        raise SystemExit('Critical settlement history database is not active; refusing startup.')
    runtime = DATA_DIR / 'litestream.runtime.json'
    write_config(runtime, active)
    (DATA_DIR / 'recovery_status.json').write_text(json.dumps({
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'active_replicas': [Path(item['path']).name for item in active],
        'databases': statuses}, indent=2), encoding='utf-8')
    print('[recovery] Ready. Active replicas: ' + ', '.join(Path(x['path']).name for x in active), flush=True)
    isolated = [x['database'] for x in statuses if x['status'] == 'isolated']
    if isolated: print('[recovery] WARNING: local-only databases: ' + ', '.join(isolated) +
        '. Their original R2 objects were left untouched.', flush=True)

if __name__ == '__main__': main()
