import os
os.environ.setdefault('APP_SECRET','test-secret-that-is-longer-than-32-characters')
from main import app, pw_hash, pw_ok, token_for, uid_from

def test_password_hash_roundtrip():
    h=pw_hash('long-password-123')
    assert pw_ok('long-password-123',h)
    assert not pw_ok('wrong-password',h)

def test_signed_token_roundtrip():
    assert uid_from(token_for(42))==42

def test_health_route_exists():
    assert any(getattr(r,'path',None)=='/health' for r in app.routes)

def test_account_scoped_tables_exist():
    from main import PaperTrade, UserSetting
    assert PaperTrade.__tablename__=='paper_trades'
    assert UserSetting.__tablename__=='user_settings'


def test_direction_probability_reliability_diagnostics():
    from core.engine import _binary_reliability
    import numpy as np
    probs=np.array([0.1,0.2,0.8,0.9])
    actual=np.array([0,0,1,1])
    ece,bins=_binary_reliability(probs,actual,bins=5)
    assert 0.0 <= ece <= 1.0
    assert round(ece,2) == 0.15
    assert sum(row['count'] for row in bins) == 4



def test_orderbook_derives_both_executable_asks():
    from core.engine import analyze_orderbook
    book = {
        'yes_dollars': [['0.41', '12'], ['0.43', '8']],
        'no_dollars': [['0.55', '9'], ['0.57', '7']],
    }
    result = analyze_orderbook(book)
    assert round(result['yes_bid'], 2) == 0.43
    assert round(result['no_bid'], 2) == 0.57
    assert round(result['yes_ask'], 2) == 0.43
    assert round(result['no_ask'], 2) == 0.57


def test_orderbook_missing_side_does_not_fabricate_opposite_ask():
    from core.engine import analyze_orderbook
    result = analyze_orderbook({'yes_dollars': [['0.42', '10']], 'no_dollars': []})
    assert round(result['no_ask'], 2) == 0.58
    assert result['yes_ask'] != result['yes_ask']  # NaN: no NO bid means no executable YES ask


def test_direction_resolver_uses_all_three_classes_without_false_majority_requirement():
    from core.flip_engine import resolve_direction
    result = resolve_direction({'available': True, 'p_up': 0.39, 'p_down': 0.24, 'p_flat': 0.37})
    assert result['direction'] == 'UP'
    assert round(result['probability'], 2) == 0.39
    assert result['abstain'] is False


def test_direction_resolver_abstains_when_flat_is_the_leading_class():
    from core.flip_engine import resolve_direction
    result = resolve_direction({'available': True, 'p_up': 0.31, 'p_down': 0.29, 'p_flat': 0.40})
    assert result['direction'] == 'NEUTRAL'
    assert result['abstain'] is True
    assert 'FLAT' in result['reason']


def test_direction_resolver_abstains_when_up_down_are_too_close():
    from core.flip_engine import resolve_direction
    result = resolve_direction({'available': True, 'p_up': 0.37, 'p_down': 0.33, 'p_flat': 0.30})
    assert result['direction'] == 'NEUTRAL'
    assert result['abstain'] is True


def test_direction_resolver_handles_invalid_probabilities_safely():
    from core.flip_engine import resolve_direction
    result = resolve_direction({'available': True, 'p_up': None, 'p_down': 0.4, 'p_flat': 0.6})
    assert result['direction'] == 'NEUTRAL'
    assert result['abstain'] is True


def test_cfbenchmarks_parser_accepts_only_valid_eth_ticks():
    import json
    from core.kalshi_settlement_feed import _parse_value_message
    message = {
        "type": "cfbenchmarks_value",
        "sending_ts_ms": 1710000001000,
        "msg": {
            "index_id": "ETHUSD_RTI", "received_at": 1710000000500,
            "data": json.dumps({"type": "value", "id": "ETHUSD_RTI", "time": 1710000000000, "value": "3500.25"}),
            "avg_60s_data": {"value": "3500.10", "window_size": 59},
            "last_60s_windowed_average_15min": {"value": "3500.20", "window_size": 42},
        },
    }
    parsed = _parse_value_message(message)
    assert parsed["value"] == 3500.25
    assert parsed["avg_60s"] == 3500.10
    assert parsed["closing_window_average"] == 3500.20
    message["msg"]["index_id"] = "BRTI"
    assert _parse_value_message(message) is None


def test_cfbenchmarks_ed25519_handshake_signature(monkeypatch):
    import base64
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from core.kalshi_settlement_feed import signed_headers
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    monkeypatch.setenv("KALSHI_API_KEY_ID", "test-key-id")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PEM", pem)
    headers = signed_headers(timestamp_ms=123456789)
    signature = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
    key.public_key().verify(signature, b"123456789GET/trade-api/ws/v2")
    assert headers["KALSHI-ACCESS-KEY"] == "test-key-id"


def test_cfbenchmarks_window_average_uses_pre_boundary_sixty_second_interval(tmp_path, monkeypatch):
    from core import kalshi_settlement_feed as feed
    monkeypatch.setattr(feed, "DB_PATH", tmp_path / "ticks.sqlite3")
    conn = feed._db()
    conn.executemany("INSERT INTO cfbenchmarks_ticks VALUES(?,?,?,?,?)", [
        (1000, 1100, "ETHUSD_RTI", 100.0, "{}"),
        (2000, 2100, "ETHUSD_RTI", 102.0, "{}"),
        (3000, 3100, "ETHUSD_RTI", 104.0, "{}"),
    ])
    conn.commit(); conn.close()
    result = feed.get_window_average(1000, 3000, min_samples=2)
    assert result["available"] is True
    assert result["sample_count"] == 2
    assert result["average"] == 101.0
    assert result["window_start_ts_ms_inclusive"] == 1000
    assert result["window_end_ts_ms_exclusive"] == 3000


def test_official_market_bounds_are_exactly_15_minutes():
    from core.official_settlement import market_bounds
    result = market_bounds({"ticker":"KXETH15M-26DEC211000-00", "close_time":"2026-12-21T15:15:00Z", "open_time":"2026-12-21T15:00:00Z"})
    assert result is not None
    assert result[1] - result[0] == 900_000
    assert market_bounds({"ticker":"KXETH15M-bad", "close_time":"not-a-time"}) is None


def test_official_market_bounds_can_use_fixed_series_duration():
    from core.official_settlement import market_bounds
    result = market_bounds({"ticker":"KXETH15M-26DEC211000-00", "close_time":"2026-12-21T15:15:00Z"})
    assert result is not None
    assert result[1] - result[0] == 900_000


def test_official_features_require_complete_opening_window(monkeypatch):
    from core import official_settlement as official
    monkeypatch.setattr(official, "get_window_average", lambda *a, **k: {"available":False,"sample_count":12})
    result = official.build_official_features({"ticker":"KXETH15M-test", "close_time":"2026-12-21T15:15:00Z", "open_time":"2026-12-21T15:00:00Z"}, now_ms=1797865500000)
    assert result["available"] is False
    assert "opening 60-second" in result["reason"]



def test_primary_prediction_waits_without_validated_official_settlement_probability():
    from main import primary_settlement_call
    result = primary_settlement_call(None, 87)
    assert result['direction'] == 'WAIT'
    assert result['probability'] is None
    assert '87/250' in result['reason']
    assert 'Binance is supporting context only' in result['reason']


def test_primary_prediction_uses_official_yes_no_probability():
    from main import primary_settlement_call
    yes = primary_settlement_call(0.73, 250)
    no = primary_settlement_call(0.31, 250)
    assert yes['direction'] == 'YES'
    assert round(yes['probability'], 2) == 0.73
    assert no['direction'] == 'NO'
    assert round(no['probability'], 2) == 0.69
