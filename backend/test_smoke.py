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
