"""Short-horizon ETH trade-tick intelligence for V8.6.

This module describes recent tape movement only. It does not generate a
forecast probability, replace completed-candle models, or authorize trades.
"""
from __future__ import annotations
from typing import Any, Iterable
import math
import time


def _window_change(ticks: list[tuple[float, float]], seconds: float, now: float) -> tuple[float, int, float]:
    cutoff = now - seconds
    selected = [(ts, px) for ts, px in ticks if ts >= cutoff and math.isfinite(px) and px > 0]
    if len(selected) < 2:
        return float("nan"), len(selected), 0.0
    first_ts, first_px = selected[0]
    last_ts, last_px = selected[-1]
    coverage = max(0.0, min(seconds, last_ts - first_ts))
    if first_px <= 0:
        return float("nan"), len(selected), coverage
    return last_px / first_px - 1.0, len(selected), coverage


def analyze_tick_tape(ticks: Iterable[tuple[float, float]] | None,
                      current_direction: str | None = None,
                      now: float | None = None) -> dict[str, Any]:
    """Summarize fresh 10s/30s WebSocket tick movement conservatively."""
    now = time.time() if now is None else float(now)
    clean: list[tuple[float, float]] = []
    for item in (ticks or []):
        try:
            ts, price = float(item[0]), float(item[1])
            if math.isfinite(ts) and math.isfinite(price) and price > 0 and ts <= now + 1:
                clean.append((ts, price))
        except (TypeError, ValueError, IndexError):
            continue
    clean.sort(key=lambda x: x[0])
    clean = [(ts, px) for ts, px in clean if now - ts <= 65]
    change_10, count_10, coverage_10 = _window_change(clean, 10, now)
    change_30, count_30, coverage_30 = _window_change(clean, 30, now)
    latest_age = now - clean[-1][0] if clean else float("inf")
    fresh = latest_age <= 5
    enough = count_10 >= 3 and count_30 >= 5 and coverage_10 >= 3 and coverage_30 >= 10
    direction = "NEUTRAL"
    strength = 0.0
    if fresh and enough and math.isfinite(change_10) and math.isfinite(change_30):
        # Both windows must agree; the thresholds are tape descriptors, not
        # statistically calibrated probabilities.
        if change_10 >= 0.00008 and change_30 >= 0.00012:
            direction = "UP"
        elif change_10 <= -0.00008 and change_30 <= -0.00012:
            direction = "DOWN"
        strength = min(1.0, (abs(change_10) / 0.0004 + abs(change_30) / 0.0006) / 2)
    base = str(current_direction or "NEUTRAL").upper()
    opposing = direction in ("UP", "DOWN") and base in ("UP", "DOWN") and direction != base
    aligned = direction in ("UP", "DOWN") and base == direction
    if not fresh:
        status = "STALE TICK TAPE"
    elif not enough:
        status = "COLLECTING TICKS"
    elif direction == "NEUTRAL":
        status = "NO CLEAR SHORT-TERM MOMENTUM"
    elif opposing:
        status = "LIVE MOMENTUM OPPOSES CALL"
    elif aligned:
        status = "LIVE MOMENTUM ALIGNS"
    else:
        status = "LIVE MOMENTUM DETECTED"
    return {
        "available": bool(fresh and enough), "fresh": bool(fresh),
        "direction": direction, "status": status, "strength": float(strength),
        "change_10s": change_10, "change_30s": change_30,
        "ticks_10s": count_10, "ticks_30s": count_30,
        "coverage_10s": coverage_10, "coverage_30s": coverage_30,
        "latest_age_seconds": latest_age, "opposes_call": bool(opposing),
        "aligns_call": bool(aligned),
        "note": "Live trade-tick momentum is a short-term tape diagnostic, not a calibrated probability or trade instruction."
    }
