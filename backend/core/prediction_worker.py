"""Background Binance candle/model worker for the Streamlit dashboard.

Network I/O and CPU-heavy proxy fitting run outside Streamlit's script thread.
The dashboard only reads an immutable snapshot, so a slow refresh cannot block
normal widget rendering or trigger a spinner on every Streamlit rerun.
"""
from __future__ import annotations
import threading
import time
import os
from pathlib import Path
from typing import Any
import joblib

from engine import DATA_DIR, get_eth_history, train_and_evaluate, multi_timeframe_summary, make_features
from v8_features import three_class_prediction
from core.r2_artifacts import backup_artifact, restore_artifact

_LOCK = threading.RLock()
_WAKE = threading.Event()
_THREAD: threading.Thread | None = None
_CONFIG: tuple[int, int, float] | None = None
_STATE: dict[str, Any] = {
    "status": "starting", "snapshot": None, "last_success": None,
    "last_error": None, "busy": False, "generation": 0,
}
_POLL_SECONDS = 60
_SNAPSHOT_PATH = Path(os.getenv("KALSHI_SNAPSHOT_PATH", str(DATA_DIR / "prediction_snapshot.joblib")))
_SNAPSHOT_MAX_AGE_SECONDS = max(300, int(os.getenv("SNAPSHOT_MAX_AGE_SECONDS", "43200")))


def _load_cached_snapshot() -> None:
    """Restore a recent last-good model snapshot for fast dashboard warm start."""
    try:
        if not _SNAPSHOT_PATH.is_file():
            restore_artifact(_SNAPSHOT_PATH)
        if not _SNAPSHOT_PATH.is_file():
            return
        payload = joblib.load(_SNAPSHOT_PATH)
        if not isinstance(payload, dict) or not isinstance(payload.get("snapshot"), dict):
            return
        saved_at = float(payload.get("saved_at", 0))
        age = max(0.0, time.time() - saved_at)
        if age > _SNAPSHOT_MAX_AGE_SECONDS:
            return
        snap = payload["snapshot"]
        with _LOCK:
            _STATE.update(snapshot=snap, last_success=saved_at, last_error=None,
                          status="cached", busy=False,
                          generation=int(_STATE.get("generation", 0)) + 1)
    except Exception as exc:
        with _LOCK:
            _STATE["last_error"] = f"Cached snapshot could not be restored: {type(exc).__name__}: {str(exc)[:180]}"


def _persist_snapshot(snapshot: dict[str, Any]) -> None:
    """Write last-good snapshot atomically; failed writes never damage prior cache."""
    try:
        _SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _SNAPSHOT_PATH.with_suffix(_SNAPSHOT_PATH.suffix + ".tmp")
        joblib.dump({"saved_at": time.time(), "snapshot": snapshot}, tmp, compress=3)
        os.replace(tmp, _SNAPSHOT_PATH)
        backup_artifact(_SNAPSHOT_PATH)
    except Exception as exc:
        with _LOCK:
            _STATE["last_error"] = f"Snapshot cache write failed: {type(exc).__name__}: {str(exc)[:180]}"


_load_cached_snapshot()


def _worker() -> None:
    global _CONFIG
    last_fetch = 0.0
    last_candle_key = None
    while True:
        _WAKE.wait(timeout=1.0)
        _WAKE.clear()
        now = time.time()
        with _LOCK:
            config = _CONFIG
            existing = _STATE.get("snapshot")
        if config is None:
            continue
        config_changed = existing is None or existing.get("config") != config
        if not config_changed and now - last_fetch < _POLL_SECONDS:
            continue
        with _LOCK:
            _STATE.update(status="refreshing" if existing else "loading initial data", busy=True)
        try:
            days, horizon, confidence = config
            candles = get_eth_history(days)
            candle_key = str(candles.close_time.iloc[-1])
            # Refitting only when the completed candle changes (or settings change).
            if config_changed or candle_key != last_candle_key or existing is None:
                model = train_and_evaluate(candles, horizon, confidence)
                three_class = three_class_prediction(candles, horizon)
                timeframes = multi_timeframe_summary(candles)
                feature_snapshot = make_features(candles).iloc[-1].to_dict()
                snap = {
                    "config": config, "candles": candles, "model": model,
                    "three_class": three_class, "timeframes": timeframes,
                    "feature_snapshot": feature_snapshot,
                    "candle_key": candle_key,
                }
                _persist_snapshot(snap)
                with _LOCK:
                    _STATE.update(snapshot=snap, last_success=time.time(),
                                  last_error=None, status="live", generation=int(_STATE["generation"])+1)
                last_candle_key = candle_key
            else:
                # Fresh download, same completed candle: update candles for chart
                # freshness but reuse the fitted model/probabilities.
                snap = dict(existing)
                snap["candles"] = candles
                _persist_snapshot(snap)
                with _LOCK:
                    _STATE.update(snapshot=snap, last_success=time.time(), last_error=None, status="live")
            last_fetch = time.time()
        except Exception as exc:
            with _LOCK:
                _STATE.update(last_error=f"{type(exc).__name__}: {str(exc)[:260]}",
                              status="stale data" if _STATE.get("snapshot") else "unavailable")
            last_fetch = time.time()
        finally:
            with _LOCK:
                _STATE["busy"] = False


def start_prediction_worker(days: int, horizon: int, confidence: float) -> None:
    """Start/reconfigure one process-wide worker without blocking the UI."""
    global _THREAD, _CONFIG
    config = (int(days), int(horizon), float(confidence))
    with _LOCK:
        if _CONFIG != config:
            _CONFIG = config
            _WAKE.set()
        if _THREAD is None or not _THREAD.is_alive():
            _THREAD = threading.Thread(target=_worker, name="binance-model-worker", daemon=True)
            _THREAD.start()


def get_prediction_snapshot() -> dict[str, Any]:
    with _LOCK:
        state = dict(_STATE)
        # Snapshot values are replaced atomically and treated as read-only by UI.
        state["snapshot"] = _STATE.get("snapshot")
    if state.get("last_success"):
        state["age_seconds"] = max(0.0, time.time() - state["last_success"])
    else:
        state["age_seconds"] = None
    return state
