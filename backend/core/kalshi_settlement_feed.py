"""Authenticated, read-only Kalshi CF Benchmarks ETH index collector.

This module deliberately collects and validates benchmark observations only. It
never places orders and never treats Binance spot as a settlement substitute.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import websocket
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from cryptography.hazmat.primitives import hashes

WS_URL = os.getenv("KALSHI_WS_URL", "wss://external-api-ws.kalshi.com/trade-api/ws/v2")
WS_SIGN_PATH = "/trade-api/ws/v2"
INDEX_ID = "ETHUSD_RTI"
STALE_AFTER_SECONDS = max(3, int(os.getenv("CFB_STALE_SECONDS", "8")))
DATA_DIR = Path(os.getenv("KALSHI_DATA_DIR", "./data"))
DB_PATH = Path(os.getenv("CFB_OBSERVATIONS_DB", str(DATA_DIR / "cfbenchmarks_observations.sqlite3")))

_LOCK = threading.RLock()
_STATE: dict[str, Any] = {
    "status": "unconfigured", "source": "Kalshi CF Benchmarks",
    "index_id": INDEX_ID, "last_value": None, "source_ts_ms": None,
    "received_at_ms": None, "avg_60s": None, "avg_60s_window_size": None,
    "last_60s_windowed_average_15min": None, "closing_window_size": None,
    "available_indices": [], "connected": False, "last_error": None,
    "messages_received": 0, "messages_accepted": 0,
}
_THREAD: threading.Thread | None = None
_STOP = threading.Event()
_WS_APP: websocket.WebSocketApp | None = None


def _credentials() -> tuple[str, str] | None:
    key_id = os.getenv("KALSHI_API_KEY_ID", "").strip()
    pem = os.getenv("KALSHI_PRIVATE_KEY_PEM", "")
    pem_path = os.getenv("KALSHI_PRIVATE_KEY_PATH", "").strip()
    if not pem and pem_path:
        try:
            pem = Path(pem_path).read_text(encoding="utf-8")
        except Exception:
            return None
    if not key_id or not pem.strip():
        return None
    return key_id, pem


def signed_headers(method: str = "GET", path: str = WS_SIGN_PATH,
                   timestamp_ms: int | None = None) -> dict[str, str]:
    """Create Kalshi handshake headers using the registered PEM key type."""
    credentials = _credentials()
    if not credentials:
        raise RuntimeError("Kalshi API credentials are not configured in backend environment.")
    key_id, pem = credentials
    ts = str(timestamp_ms if timestamp_ms is not None else int(time.time() * 1000))
    private_key = serialization.load_pem_private_key(pem.encode("utf-8"), password=None)
    message = (ts + method.upper() + path.split("?", 1)[0]).encode("utf-8")
    if isinstance(private_key, Ed25519PrivateKey):
        signature = private_key.sign(message)
    elif isinstance(private_key, rsa.RSAPrivateKey):
        signature = private_key.sign(
            message,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256().digest_size),
            hashes.SHA256(),
        )
    else:
        raise TypeError("Unsupported Kalshi private key type; use Ed25519 or RSA.")
    return {
        "KALSHI-ACCESS-KEY": key_id,
        "KALSHI-ACCESS-TIMESTAMP": ts,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode("ascii"),
    }


def _db() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS cfbenchmarks_ticks (
        source_ts_ms INTEGER PRIMARY KEY, received_at_ms INTEGER NOT NULL,
        index_id TEXT NOT NULL, value REAL NOT NULL, raw_json TEXT NOT NULL
    )""")
    return conn


def _parse_value_message(payload: dict[str, Any]) -> dict[str, Any] | None:
    if payload.get("type") != "cfbenchmarks_value":
        return None
    msg = payload.get("msg") or {}
    if msg.get("index_id") != INDEX_ID:
        return None
    raw = msg.get("data")
    try:
        frame = json.loads(raw) if isinstance(raw, str) else (raw or {})
        source_ts_ms = int(frame.get("time"))
        value = float(frame.get("value"))
        received_at_ms = int(msg.get("received_at") or payload.get("sending_ts_ms") or time.time() * 1000)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    if source_ts_ms <= 0 or not math.isfinite(value) or value <= 0:
        return None
    avg = msg.get("avg_60s_data") or {}
    close_avg = msg.get("last_60s_windowed_average_15min") or {}
    try:
        avg_value = float(avg.get("value")) if avg.get("value") is not None else None
    except (TypeError, ValueError):
        avg_value = None
    try:
        close_value = float(close_avg.get("value")) if close_avg.get("value") is not None else None
    except (TypeError, ValueError):
        close_value = None
    return {
        "source_ts_ms": source_ts_ms, "received_at_ms": received_at_ms,
        "value": value, "avg_60s": avg_value,
        "avg_60s_window_size": avg.get("window_size"),
        "closing_window_average": close_value,
        "closing_window_size": close_avg.get("window_size"),
        "raw": payload,
    }


def _accept_tick(tick: dict[str, Any]) -> bool:
    with _LOCK:
        previous = _STATE.get("source_ts_ms")
        if previous is not None and tick["source_ts_ms"] <= int(previous):
            return False
    conn = _db()
    try:
        conn.execute(
            "INSERT OR IGNORE INTO cfbenchmarks_ticks(source_ts_ms,received_at_ms,index_id,value,raw_json) VALUES(?,?,?,?,?)",
            (tick["source_ts_ms"], tick["received_at_ms"], INDEX_ID, tick["value"], json.dumps(tick["raw"], separators=(",", ":"))),
        )
        conn.commit()
    finally:
        conn.close()
    with _LOCK:
        _STATE.update(
            status="live", connected=True, last_value=tick["value"],
            source_ts_ms=tick["source_ts_ms"], received_at_ms=tick["received_at_ms"],
            avg_60s=tick["avg_60s"], avg_60s_window_size=tick["avg_60s_window_size"],
            last_60s_windowed_average_15min=tick["closing_window_average"],
            closing_window_size=tick["closing_window_size"], last_error=None,
            messages_accepted=int(_STATE.get("messages_accepted", 0)) + 1,
        )
    return True


def get_window_average(start_ts_ms: int, end_ts_ms: int, min_samples: int = 1) -> dict[str, Any]:
    """Average source ticks in the CF interval [start, end), never proxy prices.

    The endpoint is exclusive because KXETH15M asks for the 60 seconds before
    the boundary, not a tick at the boundary itself.
    """
    if end_ts_ms <= start_ts_ms:
        return {"available": False, "reason": "Invalid settlement window boundaries."}
    conn = _db()
    try:
        rows = conn.execute(
            "SELECT source_ts_ms,value FROM cfbenchmarks_ticks WHERE source_ts_ms>=? AND source_ts_ms<? ORDER BY source_ts_ms",
            (int(start_ts_ms), int(end_ts_ms)),
        ).fetchall()
    finally:
        conn.close()
    if len(rows) < int(min_samples):
        return {"available": False, "reason": f"Insufficient official benchmark observations ({len(rows)}/{min_samples}).", "sample_count": len(rows)}
    vals = [float(row[1]) for row in rows]
    return {"available": True, "average": sum(vals) / len(vals), "sample_count": len(vals),
            "window_start_ts_ms_inclusive": int(start_ts_ms), "window_end_ts_ms_exclusive": int(end_ts_ms),
            "first_source_ts_ms": int(rows[0][0]), "last_source_ts_ms": int(rows[-1][0])}


def get_feed_snapshot() -> dict[str, Any]:
    with _LOCK:
        state = dict(_STATE)
    if state.get("source_ts_ms"):
        age = max(0.0, time.time() - (int(state["source_ts_ms"]) / 1000.0))
        state["age_seconds"] = age
        if age > STALE_AFTER_SECONDS:
            state["status"] = "stale"
            state["connected"] = False
    else:
        state["age_seconds"] = None
        if not _credentials():
            state["status"] = "unconfigured"
            state["last_error"] = "Add KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PEM to Render backend environment."
    return state


def _run_connection() -> None:
    global _WS_APP
    headers = signed_headers()

    def on_open(ws):
        with _LOCK:
            _STATE.update(status="connected; awaiting ETH index", connected=True, last_error=None)
        ws.send(json.dumps({"id": 1, "cmd": "subscribe", "params": {
            "channels": ["cfbenchmarks_value"], "index_ids": [INDEX_ID]}}))

    def on_message(ws, raw_message):
        try:
            payload = json.loads(raw_message)
        except Exception:
            with _LOCK:
                _STATE["last_error"] = "Received malformed JSON from Kalshi WebSocket."
            return
        with _LOCK:
            _STATE["messages_received"] = int(_STATE.get("messages_received", 0)) + 1
        if payload.get("type") == "subscribed" and (payload.get("msg") or {}).get("channel") == "cfbenchmarks_value":
            sid = (payload.get("msg") or {}).get("sid")
            if sid is not None:
                ws.send(json.dumps({"id": 2, "cmd": "update_subscription", "params": {
                    "sid": sid, "action": "indexlist"}}))
            return
        if payload.get("type") == "cfbenchmarks_value_indexlist":
            indices = (payload.get("msg") or {}).get("index_ids") or []
            with _LOCK:
                _STATE["available_indices"] = list(indices)
            if INDEX_ID not in indices:
                with _LOCK:
                    _STATE.update(status="invalid: ETHUSD_RTI not available", last_error="Kalshi did not list ETHUSD_RTI as an available index on this connection.")
            return
        tick = _parse_value_message(payload)
        if tick:
            _accept_tick(tick)
        elif payload.get("type") == "error":
            msg = payload.get("msg") or {}
            with _LOCK:
                _STATE["last_error"] = f"Kalshi WebSocket error {msg.get('code', '')}: {str(msg.get('msg', 'unknown'))[:160]}"

    def on_error(ws, error):
        with _LOCK:
            _STATE.update(status="disconnected", connected=False, last_error=f"WebSocket error: {type(error).__name__}")

    def on_close(ws, status_code, message):
        with _LOCK:
            _STATE.update(status="disconnected", connected=False)

    _WS_APP = websocket.WebSocketApp(WS_URL, header=headers, on_open=on_open,
                                     on_message=on_message, on_error=on_error, on_close=on_close)
    _WS_APP.run_forever(ping_interval=20, ping_timeout=10, reconnect=0)


def _worker() -> None:
    backoff = 1.0
    while not _STOP.is_set():
        try:
            _run_connection()
            backoff = 1.0
        except Exception as exc:
            with _LOCK:
                _STATE.update(status="disconnected", connected=False,
                              last_error=f"Connection setup failed: {type(exc).__name__}: {str(exc)[:160]}")
        if _STOP.wait(backoff):
            break
        backoff = min(60.0, backoff * 2.0)


def start_feed() -> bool:
    global _THREAD
    if not _credentials():
        with _LOCK:
            _STATE.update(status="unconfigured", connected=False,
                          last_error="Kalshi credentials are not configured; official settlement feed is disabled.")
        return False
    with _LOCK:
        if _THREAD and _THREAD.is_alive():
            return True
        _STOP.clear()
        _THREAD = threading.Thread(target=_worker, name="kalshi-cfbenchmarks-eth", daemon=True)
        _THREAD.start()
    return True


def stop_feed() -> None:
    _STOP.set()
    ws = _WS_APP
    if ws:
        try:
            ws.close()
        except Exception:
            pass
    thread = _THREAD
    if thread and thread.is_alive():
        thread.join(timeout=5)


def _reset_for_tests() -> None:
    with _LOCK:
        _STATE.update(status="unconfigured", last_value=None, source_ts_ms=None,
                      received_at_ms=None, avg_60s=None, last_60s_windowed_average_15min=None,
                      messages_received=0, messages_accepted=0, last_error=None)
