from __future__ import annotations
import os, sys, time, json, hmac, hashlib, secrets, threading, asyncio
from datetime import datetime, timedelta, timezone
from typing import Optional
import numpy as np
from fastapi import FastAPI, HTTPException, Depends, WebSocket, WebSocketDisconnect, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))
from sqlalchemy import create_engine, String, Integer, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker, Session

from core.engine import (get_all_open_eth_markets,
    get_orderbook, analyze_orderbook, build_combined_signal, multi_timeframe_summary,
    get_market_target, seconds_to_close, load_settlement_model, settlement_model_probability)
from core.v8_features import order_flow_intelligence, entry_timing
from core.prediction_worker import start_prediction_worker, get_prediction_snapshot
from core.v7_features import (classify_regime, support_resistance, fetch_cross_asset_context,
    fetch_derivatives_context, fetch_eth_taker_flow, fetch_news_risk, risk_status)
from core.flip_engine import detect_flip, resolve_direction

DATABASE_URL=os.getenv('DATABASE_URL','sqlite:///./kalshi_web.db')
if DATABASE_URL.startswith('sqlite'):
    db_engine=create_engine(DATABASE_URL, connect_args={'check_same_thread':False})
else:
    db_engine=create_engine(DATABASE_URL, pool_pre_ping=True, pool_size=5, max_overflow=10)
SessionLocal=sessionmaker(bind=db_engine, expire_on_commit=False)
class Base(DeclarativeBase): pass
class User(Base):
    __tablename__='users'
    id: Mapped[int]=mapped_column(Integer,primary_key=True)
    email: Mapped[str]=mapped_column(String(254),unique=True,index=True)
    password_hash: Mapped[str]=mapped_column(String(256))
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=lambda:datetime.now(timezone.utc))
class UserSetting(Base):
    __tablename__='user_settings'
    id: Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id: Mapped[int]=mapped_column(ForeignKey('users.id'),index=True)
    key: Mapped[str]=mapped_column(String(80))
    value: Mapped[str]=mapped_column(Text)
class PaperTrade(Base):
    __tablename__='paper_trades'
    id: Mapped[int]=mapped_column(Integer,primary_key=True)
    user_id: Mapped[int]=mapped_column(ForeignKey('users.id'),index=True)
    ticker: Mapped[str]=mapped_column(String(128))
    side: Mapped[str]=mapped_column(String(8))
    contracts: Mapped[int]=mapped_column(Integer,default=1)
    entry_price: Mapped[float]=mapped_column(Float)
    status: Mapped[str]=mapped_column(String(16),default='OPEN')
    created_at: Mapped[datetime]=mapped_column(DateTime(timezone=True),default=lambda:datetime.now(timezone.utc))
Base.metadata.create_all(db_engine)

def db():
    s=SessionLocal()
    try: yield s
    finally: s.close()
def pw_hash(password:str, salt:Optional[str]=None):
    salt=salt or secrets.token_hex(16)
    digest=hashlib.pbkdf2_hmac('sha256',password.encode(),bytes.fromhex(salt),240000).hex()
    return f'{salt}${digest}'
def pw_ok(password, stored):
    try:
        salt,digest=stored.split('$',1)
        return hmac.compare_digest(pw_hash(password,salt).split('$',1)[1],digest)
    except Exception:return False
SECRET=os.getenv('APP_SECRET','')
def token_for(uid:int):
    if len(SECRET)<32: raise RuntimeError('Set APP_SECRET to a random value of at least 32 characters.')
    payload=f'{uid}.{int(time.time())+86400*7}'
    sig=hmac.new(SECRET.encode(),payload.encode(),hashlib.sha256).hexdigest()
    return payload+'.'+sig
def uid_from(token:str):
    try:
        uid,exp,sig=token.split('.')
        payload=f'{uid}.{exp}'
        want=hmac.new(SECRET.encode(),payload.encode(),hashlib.sha256).hexdigest()
        if int(exp)<time.time() or not hmac.compare_digest(sig,want): raise ValueError()
        return int(uid)
    except Exception: raise HTTPException(401,'Invalid or expired session')
def current_user(authorization:Optional[str]=Header(None),s:Session=Depends(db)):
    if not authorization or not authorization.startswith('Bearer '): raise HTTPException(401,'Sign in required')
    uid=uid_from(authorization[7:]); user=s.get(User,uid)
    if not user: raise HTTPException(401,'Account not found')
    return user

class AuthIn(BaseModel): email:str; password:str=Field(min_length=10,max_length=200)
class PaperIn(BaseModel): ticker:str; side:str; contracts:int=Field(ge=1,le=1000); entry_price:float=Field(gt=0,lt=1)
app=FastAPI(title='Kalshi ETH Trading Terminal API',version='1.0.0')
app.add_middleware(CORSMiddleware,allow_origins=os.getenv('CORS_ORIGINS','http://localhost:3000').split(','),allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
STATE={'snapshot':None,'status':'starting','error':None,'updated':None,'generation':0}
LOCK=threading.RLock(); STOP=threading.Event(); HUB=None
_CACHE={}
def cached(key,ttl,fn):
    now=time.time(); item=_CACHE.get(key)
    if item and now-item[0]<ttl:return item[1]
    value=fn(); _CACHE[key]=(now,value); return value

def clean(v):
    if isinstance(v,dict):return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if isinstance(v,(np.integer,)):return int(v)
    if isinstance(v,(np.floating,float)):
        return float(v) if np.isfinite(v) else None
    if isinstance(v,(np.bool_,)):return bool(v)
    if isinstance(v,datetime):return v.isoformat()
    if hasattr(v,'item'):
        try:return clean(v.item())
        except Exception:pass
    return v

def make_snapshot():
    background=get_prediction_snapshot()
    fitted=background.get('snapshot')
    if fitted is None:
        raise RuntimeError(background.get('last_error') or 'V9.4 background model is preparing its first snapshot.')
    candles=fitted['candles']; model=fitted['model']; three=fitted['three_class']; tfs=fitted['timeframes']
    markets=get_all_open_eth_markets()
    if not markets: raise RuntimeError('Kalshi returned no open ETH 15-minute markets.')
    market=markets[0]
    book=get_orderbook(market.get('ticker',''))
    ob=analyze_orderbook(book) if book else {}
    combined=build_combined_signal(model,market,book,tfs)
    resolved=resolve_direction(three,combined.get('directional_prediction'),.50)
    combined['directional_prediction']=resolved['direction']; combined['direction_probability']=resolved['probability']
    if resolved['abstain']: combined['trade_status']='WAIT'
    close=seconds_to_close(market)
    flow=cached('flow',5,fetch_eth_taker_flow)
    flow_intel=order_flow_intelligence(flow,ob,candles)
    timing=entry_timing(candles,combined.get('directional_prediction'),flow_intel.get('score',np.nan),close)
    if timing.get('status')!='CONFIRMED':combined['trade_status']='WAIT'
    flip=detect_flip(candles,combined.get('directional_prediction'),three,flow_intel,None)
    if flip.get('confirmed') and flip.get('candidate') in ('UP','DOWN'):
        combined['directional_prediction']=flip['candidate']; combined['trade_status']='WAIT'
        combined['direction_probability']=three.get('p_up' if flip['candidate']=='UP' else 'p_down')
    levels=support_resistance(candles); regime=classify_regime(candles)
    cross=cached('cross',20,fetch_cross_asset_context); derivatives=cached('derivatives',30,fetch_derivatives_context); news=cached('news',120,fetch_news_risk)
    feature=fitted.get('feature_snapshot') or candles.iloc[-1].to_dict()
    settlement=load_settlement_model(); target=get_market_target(market)
    context={'binance_spot':float(model['latest_price']),'target_price':target,'seconds_to_close':close,
      'yes_bid':ob.get('yes_bid'),'yes_ask':ob.get('yes_ask'),'no_ask':(1-ob['yes_bid']) if ob.get('yes_bid') is not None else None,
      'spread':ob.get('spread'),'yes_depth_5':ob.get('yes_depth_5'),'no_depth_5':ob.get('no_depth_5'),'depth_imbalance':ob.get('depth_imbalance')}
    p_yes=settlement_model_probability(settlement,feature,context) if settlement else np.nan
    # Keep the full completed candle series for the frontend chart; no indicator calculations are rewritten.
    chart=candles.tail(240).copy()
    cols=[c for c in ['open_time','open','high','low','close','volume','ema9','ema21','ema50','ema200','bb_upper','bb_mid','bb_lower','macd','macd_signal','macd_hist','rsi','vwap'] if c in chart.columns]
    return clean({'direction':combined.get('directional_prediction'),'direction_probability':combined.get('direction_probability'),
      'p_up':three.get('p_up'),'p_down':three.get('p_down'),'p_flat':three.get('p_flat'),'three_class':three,
      'trade_status':combined.get('trade_status'),'trade_wait_reasons':combined.get('trade_wait_reasons',[]),
      'combined':combined,'model':model,'market':market,'orderbook':ob,'kalshi_p_yes':p_yes,
      'kalshi_yes_percent':ob.get('yes_ask'),'kalshi_no_percent':ob.get('no_ask'),
      'target_price':target,'support':levels.get('support'),'resistance':levels.get('resistance'),
      'regime':regime,'timeframes':tfs,'flow':flow_intel,'timing':timing,'flip':flip,
      'cross_asset':cross,'derivatives':derivatives,'news':news,'chart':chart[cols].to_dict(orient='records'),
      'market_ticker':market.get('ticker'),'seconds_to_close':close,'model_updated':datetime.now(timezone.utc).isoformat()})

def worker_loop():
    while not STOP.is_set():
        try:
            snap=make_snapshot()
            with LOCK: STATE.update(snapshot=snap,status='live',error=None,updated=time.time(),generation=STATE['generation']+1)
        except Exception as e:
            with LOCK: STATE.update(status='stale' if STATE['snapshot'] else 'unavailable',error=f'{type(e).__name__}: {str(e)[:300]}')
        STOP.wait(int(os.getenv('MARKET_REFRESH_SECONDS','20')))
@app.on_event('startup')
def start_worker():
    start_prediction_worker(14,15,.55)
    threading.Thread(target=worker_loop,name='market-snapshot-worker',daemon=True).start()
@app.on_event('shutdown')
def stop_worker(): STOP.set()
@app.get('/health')
def health(): return {'ok':True,'service':'kalshi-api','status':STATE['status']}
@app.post('/auth/register')
def register(data:AuthIn,s:Session=Depends(db)):
    email=data.email.strip().lower()
    if '@' not in email: raise HTTPException(400,'Enter a valid email address')
    if s.query(User).filter_by(email=email).first(): raise HTTPException(409,'Account already exists')
    u=User(email=email,password_hash=pw_hash(data.password));s.add(u);s.commit();s.refresh(u)
    return {'token':token_for(u.id),'email':u.email}
@app.post('/auth/login')
def login(data:AuthIn,s:Session=Depends(db)):
    u=s.query(User).filter_by(email=data.email.strip().lower()).first()
    if not u or not pw_ok(data.password,u.password_hash): raise HTTPException(401,'Email or password is incorrect')
    return {'token':token_for(u.id),'email':u.email}
@app.get('/auth/me')
def me(u:User=Depends(current_user)):return {'id':u.id,'email':u.email}
@app.get('/api/snapshot')
def snapshot(u:User=Depends(current_user)):
    with LOCK: state=dict(STATE)
    return {'status':state['status'],'error':state['error'],'updated':state['updated'],'generation':state['generation'],'data':state['snapshot']}
@app.get('/api/paper-trades')
def paper_trades(u:User=Depends(current_user),s:Session=Depends(db)):
    rows=s.query(PaperTrade).filter_by(user_id=u.id).order_by(PaperTrade.id.desc()).limit(200).all()
    return [{'id':x.id,'ticker':x.ticker,'side':x.side,'contracts':x.contracts,'entry_price':x.entry_price,'status':x.status,'created_at':x.created_at.isoformat()} for x in rows]
@app.post('/api/paper-trades')
def add_paper_trade(data:PaperIn,u:User=Depends(current_user),s:Session=Depends(db)):
    side=data.side.upper()
    if side not in ('YES','NO'):raise HTTPException(400,'Side must be YES or NO')
    with LOCK: snap=STATE.get('snapshot')
    if not snap or data.ticker!=snap.get('market_ticker'):raise HTTPException(400,'Trade ticker is not the current displayed market')
    row=PaperTrade(user_id=u.id,ticker=data.ticker,side=side,contracts=data.contracts,entry_price=data.entry_price)
    s.add(row);s.commit();s.refresh(row)
    return {'id':row.id,'status':'OPEN','mode':'SIMULATED_ONLY'}
@app.websocket('/ws')
async def websocket_endpoint(ws:WebSocket):
    await ws.accept(); token=ws.query_params.get('token','')
    try:
        uid=uid_from(token)
        while True:
            with LOCK: payload={'status':STATE['status'],'error':STATE['error'],'updated':STATE['updated'],'generation':STATE['generation'],'data':STATE['snapshot']}
            await ws.send_json(clean(payload)); await asyncio.sleep(2)
    except (WebSocketDisconnect,Exception):
        try: await ws.close()
        except Exception: pass
