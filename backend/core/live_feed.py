"""Resilient ETHUSDT spot monitor: Binance trade WebSocket + REST fallback.

This module is display/monitoring only. The forecasting models continue to use
completed OHLCV candles; a spot quote never becomes a model probability.
"""
from __future__ import annotations
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any

import requests

_LOCK = threading.Lock()
_STATE: dict[str, Any] = {
    "price": None, "received_at": None, "event_time": None,
    "source": "none", "ws_connected": False, "status": "starting",
    "last_error": None, "reconnect_count": 0, "last_attempt": None,
}
_STARTED = False
_TICK_HISTORY: deque[tuple[float, float]] = deque(maxlen=5000)
_STOP = threading.Event()
_WS_URLS = (
    "wss://stream.binance.com:9443/ws/ethusdt@trade",
    "wss://stream.binance.com:443/ws/ethusdt@trade",
    "wss://data-stream.binance.vision:443/ws/ethusdt@trade",
)
_REST_URLS = (
    "https://api.binance.com/api/v3/ticker/price?symbol=ETHUSDT",
    "https://data-api.binance.vision/api/v3/ticker/price?symbol=ETHUSDT",
)
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "KalshiETH-FeedMonitor/8.4"})


def _rest_backup() -> bool:
    """Fetch a spot ticker only while the trade stream is stale."""
    errors = []
    for url in _REST_URLS:
        try:
            response = _SESSION.get(url, timeout=3.5)
            response.raise_for_status()
            price = float(response.json()["price"])
            if price <= 0:
                raise ValueError("non-positive price")
            now = time.time()
            with _LOCK:
                # Never overwrite a newer WebSocket tick with a slower REST reply.
                ws_fresh = (_STATE.get("source") == "Binance WebSocket" and
                            _STATE.get("received_at") and now - _STATE["received_at"] <= 5)
                if not ws_fresh:
                    _STATE.update(price=price, received_at=now, event_time=now,
                                  source="Binance REST backup", status="backup price active",
                                  last_error=None)
            return True
        except Exception as exc:
            errors.append(f"{url.split('/')[2]}: {str(exc)[:130]}")
    with _LOCK:
        _STATE["last_error"] = " | ".join(errors)[:360]
        if not _STATE.get("received_at") or time.time() - _STATE["received_at"] > 8:
            _STATE["status"] = "disconnected"
    return False


def _run() -> None:
    try:
        import websocket
    except Exception as exc:
        with _LOCK:
            _STATE.update(status="backup only", last_error=f"WebSocket library unavailable: {exc}")
        while not _STOP.is_set():
            _rest_backup()
            _STOP.wait(2.5)
        return

    endpoint_index = 0
    while not _STOP.is_set():
        url = _WS_URLS[endpoint_index % len(_WS_URLS)]
        endpoint_index += 1
        with _LOCK:
            _STATE.update(status="connecting", last_attempt=time.time(), ws_connected=False)

        def on_open(ws):
            with _LOCK:
                _STATE.update(ws_connected=True, status="connected", last_error=None)

        def on_message(ws, message):
            try:
                data = json.loads(message)
                price = float(data["p"])
                event_ms = int(data.get("T", data.get("E", 0)))
                now = time.time()
                with _LOCK:
                    _TICK_HISTORY.append((now, price))
                    _STATE.update(price=price, received_at=now,
                                  event_time=event_ms / 1000 if event_ms else now,
                                  source="Binance WebSocket", ws_connected=True,
                                  status="connected", last_error=None)
            except Exception as exc:
                with _LOCK:
                    _STATE["last_error"] = f"Invalid WebSocket tick: {str(exc)[:180]}"

        def on_error(ws, error):
            with _LOCK:
                _STATE.update(ws_connected=False, status="reconnecting",
                              last_error=str(error)[:240])

        def on_close(ws, code, msg):
            with _LOCK:
                _STATE.update(ws_connected=False, status="reconnecting")
                _STATE["reconnect_count"] += 1

        try:
            app = websocket.WebSocketApp(url, on_open=on_open, on_message=on_message,
                                         on_error=on_error, on_close=on_close)
            app.run_forever(ping_interval=20, ping_timeout=10, ping_payload="kalshi-eth-v84")
        except Exception as exc:
            with _LOCK:
                _STATE.update(ws_connected=False, status="reconnecting",
                              last_error=str(exc)[:240])
                _STATE["reconnect_count"] += 1

        # Use REST fallback while the WebSocket retries. This loop is bounded and
        # waits interruptibly so shutdown/reload does not leave a busy worker.
        _rest_backup()
        _STOP.wait(1.5)


def _fallback_monitor() -> None:
    """Keep backup quotes fresh whenever the WebSocket has gone quiet."""
    while not _STOP.is_set():
        with _LOCK:
            last = _STATE.get("received_at")
            ws_fresh = (_STATE.get("source") == "Binance WebSocket" and last and
                        time.time() - last <= 5)
        if not ws_fresh:
            _rest_backup()
        _STOP.wait(2.5)


def start_live_feed() -> None:
    """Start the WebSocket worker and REST fallback monitor once per process."""
    global _STARTED
    with _LOCK:
        if _STARTED:
            return
        _STARTED = True
    threading.Thread(target=_run, name="eth-ws-feed", daemon=True).start()
    threading.Thread(target=_fallback_monitor, name="eth-rest-fallback", daemon=True).start()


def get_live_tick() -> dict[str, Any]:
    with _LOCK:
        result = dict(_STATE)
    age = time.time() - result["received_at"] if result.get("received_at") else None
    result["age_seconds"] = age
    result["fresh"] = age is not None and age <= 8
    result["display_price"] = result.get("price") if result["fresh"] else None
    result["updated_local"] = (datetime.fromtimestamp(result["received_at"]).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
                               if result.get("received_at") else None)
    if not result["fresh"]:
        result["status"] = "stale" if age is not None else "disconnected"
    return result


def get_tick_history() -> list[tuple[float, float]]:
    """Return a bounded copy of recent WebSocket trade ticks."""
    with _LOCK:
        return list(_TICK_HISTORY)
