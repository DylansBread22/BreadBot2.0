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
