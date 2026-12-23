"""Small, optional S3-compatible backup helper for non-SQLite model artifacts.

SQLite journals are replicated by Litestream. This module is only for atomic
single-file artifacts such as the official settlement model and UI snapshot.
"""
from __future__ import annotations
import os
from pathlib import Path


def _client():
    account = os.getenv("R2_ACCOUNT_ID", "").strip()
    bucket = os.getenv("R2_BUCKET", "").strip()
    access = os.getenv("R2_ACCESS_KEY_ID", "").strip()
    secret = os.getenv("R2_SECRET_ACCESS_KEY", "").strip()
    if not all((account, bucket, access, secret)):
        return None, None
    try:
        import boto3
        client = boto3.client(
            "s3",
            endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
            aws_access_key_id=access,
            aws_secret_access_key=secret,
            region_name="auto",
        )
        return client, bucket
    except Exception:
        return None, None


def _key(path: Path) -> str:
    prefix = os.getenv("R2_ARTIFACT_PREFIX", "kalshi-eth/artifacts").strip("/")
    return f"{prefix}/{path.name}"


def backup_artifact(path: str | Path) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    client, bucket = _client()
    if not client:
        return False
    try:
        client.upload_file(str(path), bucket, _key(path))
        return True
    except Exception:
        return False


def restore_artifact(path: str | Path) -> bool:
    path = Path(path)
    if path.exists():
        return True
    client, bucket = _client()
    if not client:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".r2tmp")
    try:
        client.download_file(bucket, _key(path), str(tmp))
        tmp.replace(path)
        return True
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass
        return False
