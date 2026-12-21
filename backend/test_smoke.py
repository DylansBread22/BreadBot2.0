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

