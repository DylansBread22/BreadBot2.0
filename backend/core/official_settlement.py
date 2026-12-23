"""Settlement-first KXETH15M feature capture and model.

Only CF Benchmarks ETHUSD_RTI observations are used for the target-aligned
features. Binance candles are deliberately excluded from this model.
"""
from __future__ import annotations
import json, math, os, sqlite3
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss
from core.kalshi_settlement_feed import DB_PATH as FEED_DB_PATH, get_window_average
from core.r2_artifacts import backup_artifact, restore_artifact

DATA_DIR = Path(os.getenv("KALSHI_DATA_DIR", str(Path(__file__).resolve().parent)))
HISTORY_DB = Path(os.getenv("KALSHI_HISTORY_DB", str(DATA_DIR / "kalshi_eth_history.sqlite3")))
MODEL_PATH = Path(os.getenv("KALSHI_OFFICIAL_MODEL_PATH", str(DATA_DIR / "official_settlement_model.joblib")))
FEATURES = ["open_avg", "current_value", "return_from_open", "volatility_60s", "volatility_300s", "seconds_to_close", "elapsed_fraction"]


def _parse_ts(value):
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def market_bounds(market):
    """Resolve the exact 15-minute interval from Kalshi market metadata."""
    ticker = str(market.get("ticker", ""))
    close = _parse_ts(market.get("close_time"))
    opened = _parse_ts(market.get("open_time"))
    if not close or not ticker.startswith("KXETH15M"):
        return None
    # KXETH15M is a fixed 15-minute series. If API metadata omits open_time,
    # infer the interval boundary from the series definition, not a spot price.
    if not opened:
        opened = close - timedelta(minutes=15)
    if abs((close - opened).total_seconds() - 900) > 2:
        return None
    return int(opened.timestamp() * 1000), int(close.timestamp() * 1000)


def _tick_values(start_ms, end_ms):
    if end_ms <= start_ms:
        return []
    conn = sqlite3.connect(str(FEED_DB_PATH), timeout=5)
    try:
        rows = conn.execute(
            "SELECT source_ts_ms,value FROM cfbenchmarks_ticks WHERE source_ts_ms>? AND source_ts_ms<=? ORDER BY source_ts_ms",
            (int(start_ms), int(end_ms)),
        ).fetchall()
        return [(int(t), float(v)) for t, v in rows if math.isfinite(float(v)) and float(v) > 0]
    except sqlite3.Error:
        return []
    finally:
        conn.close()


def _realized_vol(start_ms, end_ms, min_samples=20):
    vals = _tick_values(start_ms, end_ms)
    if len(vals) < min_samples:
        return None, len(vals)
    prices = np.asarray([v for _, v in vals], dtype=float)
    returns = np.diff(np.log(prices))
    if len(returns) < min_samples - 1:
        return None, len(vals)
    return float(np.std(returns, ddof=1)), len(vals)


def build_official_features(market, now_ms=None):
    """Build a feature row only when the official opening average is observed."""
    bounds = market_bounds(market)
    if not bounds:
        return {"available": False, "reason": "Missing or invalid KXETH15M market boundaries."}
    open_ms, close_ms = bounds
    now_ms = int(now_ms if now_ms is not None else datetime.now(timezone.utc).timestamp() * 1000)
    if now_ms <= open_ms:
        return {"available": False, "reason": "Market has not opened yet."}
    opening = get_window_average(open_ms - 60_000, open_ms, min_samples=45)
    if not opening.get("available"):
        return {"available": False, "reason": "Official opening 60-second CF benchmark average is not fully captured.", "opening_samples": opening.get("sample_count", 0)}
    latest = _tick_values(open_ms, now_ms)
    if not latest:
        return {"available": False, "reason": "No official CF benchmark observations since market open."}
    latest_ts, current_value = latest[-1]
    age_seconds = max(0.0, (now_ms - latest_ts) / 1000.0)
    if age_seconds > float(os.getenv("CFB_STALE_SECONDS", "8")):
        return {"available": False, "reason": f"Official benchmark feed is stale ({age_seconds:.1f}s).", "age_seconds": age_seconds}
    vol60, n60 = _realized_vol(max(open_ms, latest_ts - 60_000), latest_ts, min_samples=10)
    vol300, n300 = _realized_vol(max(open_ms, latest_ts - 300_000), latest_ts, min_samples=20)
    seconds_left = (close_ms - now_ms) / 1000.0
    elapsed_fraction = float(np.clip((now_ms - open_ms) / (close_ms - open_ms), 0.0, 1.0))
    opening_avg = float(opening["average"])
    features = {
        "open_avg": opening_avg,
        "current_value": float(current_value),
        "return_from_open": float(current_value / opening_avg - 1.0),
        "volatility_60s": vol60,
        "volatility_300s": vol300,
        "seconds_to_close": float(max(0.0, seconds_left)),
        "elapsed_fraction": elapsed_fraction,
    }
    return {"available": True, "features": features, "open_avg": opening_avg,
            "current_value": float(current_value), "return_from_open": features["return_from_open"],
            "seconds_to_close": float(seconds_left), "elapsed_fraction": elapsed_fraction,
            "opening_samples": opening["sample_count"], "volatility_60s_samples": n60,
            "volatility_300s_samples": n300, "age_seconds": age_seconds,
            "market_open_time": datetime.fromtimestamp(open_ms/1000, timezone.utc).isoformat(),
            "market_close_time": datetime.fromtimestamp(close_ms/1000, timezone.utc).isoformat()}


def _history_conn():
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(HISTORY_DB), timeout=10)
    conn.execute("""CREATE TABLE IF NOT EXISTS official_settlement_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL,
        captured_at TEXT NOT NULL, close_time TEXT NOT NULL,
        seconds_to_close REAL NOT NULL, feature_json TEXT NOT NULL
    )""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_official_snap_ticker ON official_settlement_snapshots(ticker,seconds_to_close)")
    conn.commit()
    return conn


def save_official_snapshot(market, official_context):
    if not official_context or not official_context.get("available"):
        return False
    f = official_context.get("features") or {}
    if any(f.get(k) is None or not math.isfinite(float(f[k])) for k in FEATURES):
        return False
    ticker = str(market.get("ticker", ""))
    close_time = official_context.get("market_close_time")
    if not ticker or not close_time:
        return False
    conn = _history_conn()
    try:
        conn.execute("INSERT INTO official_settlement_snapshots(ticker,captured_at,close_time,seconds_to_close,feature_json) VALUES(?,?,?,?,?)",
                     (ticker, datetime.now(timezone.utc).isoformat(), close_time,
                      float(f["seconds_to_close"]), json.dumps({k: float(f[k]) for k in FEATURES}, separators=(",", ":"))))
        conn.commit()
        return True
    finally:
        conn.close()


def count_official_labeled_markets():
    conn = _history_conn()
    try:
        row = conn.execute("""SELECT COUNT(DISTINCT s.ticker) FROM official_settlement_snapshots s
            JOIN market_outcomes o ON o.ticker=s.ticker WHERE o.result IN ('yes','no')
            AND s.seconds_to_close BETWEEN 0 AND 120""").fetchone()
        return int(row[0] or 0)
    except sqlite3.Error:
        return 0
    finally:
        conn.close()



def official_history_summary():
    conn = _history_conn()
    try:
        row = conn.execute("SELECT COUNT(*) AS snapshots, COUNT(DISTINCT ticker) AS markets, MAX(captured_at) AS last_capture FROM official_settlement_snapshots").fetchone()
        return {"snapshots": int(row[0] or 0), "markets_observed": int(row[1] or 0), "last_capture": row[2]}
    finally:
        conn.close()

def load_official_model():
    if not MODEL_PATH.exists():
        restore_artifact(MODEL_PATH)
    if not MODEL_PATH.exists():
        return None
    try:
        bundle = joblib.load(MODEL_PATH)
        return bundle if bundle.get("model_type") == "cfbenchmarks_kxeth15m_v1" and bundle.get("validation_passed") is True else None
    except Exception:
        return None


def predict_official_probability(bundle, official_context):
    if not bundle or not official_context or not official_context.get("available"):
        return None
    try:
        row = pd.DataFrame([[official_context["features"].get(k) for k in FEATURES]], columns=FEATURES)
        raw = float(np.clip(bundle["model"].predict_proba(row)[0, 1], 1e-5, 1-1e-5))
        logit = np.log(raw / (1 - raw))
        return float(bundle["calibrator"].predict_proba(np.array([[logit]]))[0, 1])
    except Exception:
        return None


def train_official_model(min_markets=250):
    """Train on official CF benchmark features and settled KXETH15M outcomes only."""
    conn = _history_conn()
    try:
        data = pd.read_sql_query("""SELECT s.ticker,s.close_time,s.seconds_to_close,s.feature_json,o.result
            FROM official_settlement_snapshots s JOIN market_outcomes o ON o.ticker=s.ticker
            WHERE o.result IN ('yes','no') AND s.seconds_to_close BETWEEN 0 AND 120""", conn)
    finally:
        conn.close()
    if data.empty:
        raise ValueError("No settled markets have valid official CF benchmark feature snapshots yet.")
    data["distance"] = (data.seconds_to_close - 60).abs()
    data = data.sort_values(["ticker", "distance"]).groupby("ticker", as_index=False).head(1).copy()
    data["target"] = (data.result.str.lower() == "yes").astype(int)
    parsed = []
    for raw in data.feature_json:
        try:
            obj = json.loads(raw)
            parsed.append([float(obj.get(k)) for k in FEATURES])
        except Exception:
            parsed.append([np.nan] * len(FEATURES))
    frame = pd.DataFrame(parsed, columns=FEATURES)
    frame["target"] = data.target.to_numpy()
    frame["close_time"] = data.close_time.to_numpy()
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["target"]).sort_values("close_time").reset_index(drop=True)
    if len(frame) < min_markets or frame.target.nunique() < 2:
        raise ValueError(f"Need {min_markets} distinct official-settlement labels with both outcomes; found {len(frame)}.")
    n = len(frame); fit_end = int(n * .65); cal_end = int(n * .80)
    fit, cal, test = frame.iloc[:fit_end], frame.iloc[fit_end:cal_end], frame.iloc[cal_end:]
    if min(len(fit), len(cal), len(test)) < 20 or any(x.target.nunique() < 2 for x in (fit, cal, test)):
        raise ValueError("Official settlement data does not yet have both YES and NO outcomes in every chronological partition.")
    model = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                      ("scale", StandardScaler()),
                      ("logit", LogisticRegression(C=.25, max_iter=2000, class_weight="balanced"))])
    model.fit(fit[FEATURES], fit.target.astype(int))
    cal_raw = np.clip(model.predict_proba(cal[FEATURES])[:, 1], 1e-5, 1-1e-5)
    cal_logits = np.log(cal_raw / (1-cal_raw)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, max_iter=1000).fit(cal_logits, cal.target.astype(int))
    test_raw = np.clip(model.predict_proba(test[FEATURES])[:, 1], 1e-5, 1-1e-5)
    test_logits = np.log(test_raw / (1-test_raw)).reshape(-1, 1)
    probs = calibrator.predict_proba(test_logits)[:, 1]
    actual = test.target.astype(int).to_numpy()
    baseline_p = float(fit.target.mean())
    baseline = np.full(len(actual), baseline_p)
    metrics = {
        "test_accuracy": float(accuracy_score(actual, probs >= .5)),
        "test_balanced_accuracy": float(balanced_accuracy_score(actual, probs >= .5)),
        "test_brier": float(brier_score_loss(actual, probs)),
        "test_log_loss": float(log_loss(actual, probs, labels=[0, 1])),
        "baseline_brier": float(brier_score_loss(actual, baseline)),
        "baseline_log_loss": float(log_loss(actual, baseline, labels=[0, 1])),
    }
    passed = bool(metrics["test_balanced_accuracy"] > .50 and
                  metrics["test_brier"] < metrics["baseline_brier"] and
                  metrics["test_log_loss"] < metrics["baseline_log_loss"])
    if not passed:
        raise ValueError("Official CF benchmark model did not beat the chronological constant-rate baseline on both Brier score and log loss; it remains disabled.")
    incumbent = load_official_model()
    if incumbent:
        old_raw = np.clip(incumbent["model"].predict_proba(test[FEATURES])[:, 1], 1e-5, 1-1e-5)
        old_logits = np.log(old_raw/(1-old_raw)).reshape(-1, 1)
        old_probs = incumbent["calibrator"].predict_proba(old_logits)[:, 1]
        old_brier = float(brier_score_loss(actual, old_probs))
        if metrics["test_brier"] > old_brier * 1.05:
            raise ValueError("New official model regressed versus the incumbent on the same locked test rows; incumbent retained.")
    bundle = {"model_type": "cfbenchmarks_kxeth15m_v1", "model": model, "calibrator": calibrator,
              "trained_at": datetime.now(timezone.utc).isoformat(), "markets": int(len(frame)),
              "fit_markets": int(len(fit)), "calibration_markets": int(len(cal)),
              "test_markets": int(len(test)), "validation_passed": True,
              "validation_method": "chronological 65/15/20 split; official CF Benchmarks features; calibration on disjoint block; locked test versus constant-rate baseline",
              **metrics}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODEL_PATH.with_suffix(MODEL_PATH.suffix + ".tmp")
    joblib.dump(bundle, tmp)
    os.replace(tmp, MODEL_PATH)
    # Upload only after the atomic local replacement has completed.
    if not backup_artifact(MODEL_PATH):
        raise RuntimeError("Official model was written locally but its R2 backup failed; check R2 credentials and bucket permissions before relying on this model.")
    return {k: v for k, v in bundle.items() if k not in ("model", "calibrator")}
