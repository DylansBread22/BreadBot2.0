"""Conservative reversal alerts for the Kalshi ETH 15-minute dashboard.

This module only labels reversal evidence. It never places orders or changes
trade eligibility. Signals use completed candles plus independently supplied
model/flow context; live ticks are deliberately not treated as confirmations.
"""
from datetime import datetime, timezone
import numpy as np


def detect_flip(candles, current_direction, three_class=None, flow_intel=None, realtime_intel=None):
    current = str(current_direction or "NEUTRAL").upper()
    if current not in ("UP", "DOWN"):
        return {"stage":"NO ACTIVE DIRECTION", "current":current, "candidate":"—", "score":0,
                "votes":[], "reasons":["A directional UP or DOWN call is required before reversal detection."], "confirmed":False}
    if candles is None or len(candles) < 25:
        return {"stage":"INSUFFICIENT DATA", "current":current, "candidate":"—", "score":0,
                "votes":[], "reasons":["At least 25 completed candles are required."], "confirmed":False}

    opposite = "DOWN" if current == "UP" else "UP"
    sign = -1 if current == "UP" else 1  # positive vote means evidence against current call
    last, prev = candles.iloc[-1], candles.iloc[-2]
    votes, reasons = [], []

    def add(name, opposing, detail):
        votes.append({"name":name, "opposing":bool(opposing), "detail":detail})
        if opposing: reasons.append(detail)

    ema9, ema21 = float(last.get("ema9", np.nan)), float(last.get("ema21", np.nan))
    if np.isfinite(ema9) and np.isfinite(ema21):
        against = (ema9 < ema21) if current == "UP" else (ema9 > ema21)
        add("EMA 9/21", against, f"EMA 9 crossed {'below' if current == 'UP' else 'above'} EMA 21")

    close = float(last.get("close", np.nan)); prior = float(candles.close.iloc[-4])
    momentum = close / prior - 1 if np.isfinite(close) and np.isfinite(prior) and prior else np.nan
    if np.isfinite(momentum):
        against = momentum < -0.00025 if current == "UP" else momentum > 0.00025
        add("3-candle momentum", against, f"Short momentum is {momentum:+.3%}, against the {current} call")

    macd_hist = float(last.get("macd_hist", np.nan))
    if np.isfinite(macd_hist):
        against = macd_hist < 0 if current == "UP" else macd_hist > 0
        add("MACD histogram", against, f"MACD histogram turned {'negative' if current == 'UP' else 'positive'}")

    flow_score = (flow_intel or {}).get("score", np.nan)
    try: flow_score = float(flow_score)
    except (TypeError, ValueError): flow_score = np.nan
    if np.isfinite(flow_score):
        against = flow_score < -0.20 if current == "UP" else flow_score > 0.20
        add("Order flow", against, f"Order-flow score {flow_score:+.2f} opposes {current}")

    probs = three_class or {}
    p_opp = probs.get("p_down" if current == "UP" else "p_up", np.nan)
    try: p_opp = float(p_opp)
    except (TypeError, ValueError): p_opp = np.nan
    if probs.get("available") and np.isfinite(p_opp):
        against = p_opp >= 0.48
        add("Three-class model", against, f"Model assigns {p_opp:.1%} probability to {opposite}")

    # V8.6 adds a separate live-tape vote. It can contribute to an early or
    # potential warning, but cannot by itself confirm a flip or alter trading.
    tape = realtime_intel or {}
    if tape.get("available") and tape.get("direction") in ("UP", "DOWN"):
        tape_against = tape.get("direction") == opposite
        add("Live trade-tick momentum", tape_against,
            f'Live 10s/30s tape momentum points {tape.get("direction")} ' +
            f'(10s {tape.get("change_10s", 0):+.3%}, 30s {tape.get("change_30s", 0):+.3%})')

    total = len(votes); count = sum(v["opposing"] for v in votes)
    score = count / total if total else 0.0
    # Confirmation requires independent completed-candle/flow evidence and
    # model support. Live tape is useful for warnings but cannot confirm alone.
    completed_opposing = sum(v["opposing"] for v in votes if v["name"] != "Live trade-tick momentum")
    model_supports_flip = np.isfinite(p_opp) and p_opp >= 0.52
    if completed_opposing >= 3 and model_supports_flip:
        stage = "CONFIRMED FLIP"
    elif count >= 3:
        stage = "POTENTIAL FLIP"
    elif count >= 2:
        stage = "EARLY WARNING"
    else:
        stage = "NO FLIP DETECTED"
    return {"stage":stage, "current":current, "candidate":opposite if count >= 2 else "—",
            "score":score, "opposing_votes":count, "total_votes":total,
            "votes":votes, "reasons":reasons or ["No multi-indicator reversal detected."],
            "opposite_probability":p_opp if np.isfinite(p_opp) else None,
            "confirmed":stage == "CONFIRMED FLIP"}


def update_flip_history(history, result, limit=30):
    """Append only meaningful stage/candidate transitions; caller owns persistence."""
    history = list(history or [])
    stage, candidate = result.get("stage"), result.get("candidate")
    if stage in ("EARLY WARNING", "POTENTIAL FLIP", "CONFIRMED FLIP"):
        key = (stage, candidate, result.get("current"))
        last_key = None
        if history:
            last = history[-1]
            last_key = (last.get("stage"), last.get("candidate"), last.get("current"))
        if key != last_key:
            history.append({"time":datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
                "stage":stage, "current":result.get("current"), "candidate":candidate,
                "score":result.get("score",0), "reasons":"; ".join(result.get("reasons",[]))})
    return history[-limit:]


def resolve_direction(probabilities, fallback_direction="NEUTRAL", minimum_directional_margin=0.08):
    """Choose a directional bias from calibrated DOWN/FLAT/UP probabilities.

    FLAT wins when it is the most likely class. Otherwise UP/DOWN may be shown
    as the leading directional bias when it leads the opposite direction by
    the configured margin. A sub-50% class probability is not automatically
    NEUTRAL because the remaining probability may belong to FLAT. Trade entry
    remains independently gated by entry_timing and the existing risk checks.
    """
    probs = probabilities or {}
    if not probs.get("available"):
        direction = fallback_direction if fallback_direction in ("UP", "DOWN") else "NEUTRAL"
        return {"direction": direction, "probability": None,
                "source": "combined signal", "abstain": direction == "NEUTRAL",
                "reason": "Three-class model unavailable; using combined-signal fallback." if direction != "NEUTRAL"
                         else "Three-class model unavailable and no directional fallback exists."}

    try:
        p_up = float(probs.get("p_up"))
        p_down = float(probs.get("p_down"))
        p_flat = float(probs.get("p_flat"))
    except (TypeError, ValueError):
        p_up = p_down = p_flat = float("nan")

    values = (p_down, p_flat, p_up)
    if not all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in values):
        return {"direction": "NEUTRAL", "probability": None,
                "source": "calibrated three-class proxy", "abstain": True,
                "reason": "Invalid or incomplete three-class probabilities; abstaining."}
    total = sum(values)
    if total <= 0:
        return {"direction": "NEUTRAL", "probability": None,
                "source": "calibrated three-class proxy", "abstain": True,
                "reason": "Three-class probabilities sum to zero; abstaining."}
    p_down, p_flat, p_up = (v / total for v in values)

    if p_flat >= max(p_up, p_down):
        return {"direction": "NEUTRAL", "probability": p_flat,
                "source": "calibrated three-class proxy", "abstain": True,
                "reason": "FLAT is the model's highest-probability class."}

    margin = abs(p_up - p_down)
    if margin < float(minimum_directional_margin):
        return {"direction": "NEUTRAL", "probability": max(p_up, p_down),
                "source": "calibrated three-class proxy", "abstain": True,
                "reason": f"UP/DOWN probabilities are too close ({margin:.1%} directional gap; {minimum_directional_margin:.1%} required)."}

    direction = "UP" if p_up > p_down else "DOWN"
    probability = p_up if direction == "UP" else p_down
    return {"direction": direction, "probability": probability,
            "source": "calibrated three-class proxy", "abstain": False,
            "reason": f"{direction} is the leading directional class by {margin:.1%}; FLAT probability is {p_flat:.1%}.",
            "directional_margin": margin}
