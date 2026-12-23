from __future__ import annotations
import os, sys, time, json, hmac, hashlib, secrets, threading, asyncio
from datetime import datetime, timedelta, timezone
from typing import Optional
import numpy as np
from fastapi import FastAPI, HTTPException, Depends, WebSocket, WebSocketDisconnect, Header
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))
from sqlalchemy import create_engine, String, Integer, Float, DateTime, ForeignKey, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker, Session

from core.engine import (get_all_open_eth_markets,
    get_orderbook, analyze_orderbook, build_combined_signal, multi_timeframe_summary,
    get_market_target, seconds_to_close, scan_market, get_history_summary,
    save_market_snapshot, refresh_tracked_outcomes, add_indicators)
from core.v8_features import order_flow_intelligence, entry_timing
from core.prediction_worker import start_prediction_worker, get_prediction_snapshot
from core.kalshi_settlement_feed import start_feed, stop_feed, get_feed_snapshot
from core.official_settlement import (build_official_features, save_official_snapshot,
    count_official_labeled_markets, load_official_model, predict_official_probability,
    train_official_model, official_history_summary)
from core.v7_features import (classify_regime, support_resistance, fetch_cross_asset_context,
    fetch_derivatives_context, fetch_eth_taker_flow, fetch_news_risk, risk_status)
from core.flip_engine import detect_flip, resolve_direction
from core.v8_features import learning_diagnostics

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
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Keep the market/model worker independent of HTTP request traffic.
    STOP.clear()
    start_prediction_worker(14,15,.55)
    # Optional official benchmark collector. It remains disabled until Render
    # secrets are configured; missing/stale feed never falls back to Binance.
    start_feed()
    thread=threading.Thread(target=worker_loop,name='market-snapshot-worker',daemon=True)
    thread.start()
    app.state.market_thread=thread
    try:
        yield
    finally:
        STOP.set()
        stop_feed()
        thread.join(timeout=10)

app=FastAPI(title='Kalshi ETH Trading Terminal API',version='3.0.0',lifespan=lifespan)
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

def primary_settlement_call(p_yes, labeled_count):
    """Return the primary YES/NO call without ever falling back to Binance."""
    if p_yes is None or not np.isfinite(float(p_yes)):
        return {
            'direction': 'WAIT',
            'probability': None,
            'reason': (f"Official settlement model is not validated yet "
                       f"({int(labeled_count)}/250 eligible settled markets). "
                       "Binance is supporting context only."),
        }
    probability_yes = float(np.clip(float(p_yes), 0.0, 1.0))
    direction = 'YES' if probability_yes >= 0.5 else 'NO'
    return {
        'direction': direction,
        'probability': probability_yes if direction == 'YES' else 1.0-probability_yes,
        'reason': (f"Validated official CF Benchmarks model estimates "
                   f"P(YES)={probability_yes:.1%}; primary call is {direction}."),
    }


def make_snapshot():
    background=get_prediction_snapshot()
    fitted=background.get('snapshot')
    if fitted is None:
        raise RuntimeError(background.get('last_error') or 'Background model is preparing its first snapshot; no recent cached snapshot is available.')
    candles=fitted['candles']; model=fitted['model']; three=fitted['three_class']; tfs=fitted['timeframes']
    markets=get_all_open_eth_markets()
    if not markets: raise RuntimeError('Kalshi returned no open ETH 15-minute markets.')
    # Preserve the full open-market universe for the scanner; the first market
    # remains the primary display contract as in the original migration.
    market=markets[0]
    book=get_orderbook(market.get('ticker',''))
    ob=analyze_orderbook(book) if book else {}
    combined=build_combined_signal(model,market,book,tfs)
    resolved=resolve_direction(three,combined.get('directional_prediction'))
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
        resolved = {**resolved, 'direction': flip['candidate'],
                    'probability': combined['direction_probability'],
                    'source': 'confirmed reversal overlay',
                    'reason': f"Confirmed reversal checks overrode the base directional bias to {flip['candidate']}; trade remains WAIT."}
    levels=support_resistance(candles); regime=classify_regime(candles)
    cross=cached('cross',20,fetch_cross_asset_context); derivatives=cached('derivatives',30,fetch_derivatives_context); news=cached('news',120,fetch_news_risk)
    feature=fitted.get('feature_snapshot') or candles.iloc[-1].to_dict()
    # Settlement-first model: only CF Benchmarks-derived features and official
    # Kalshi KXETH15M outcomes are eligible. The legacy Binance proxy model is
    # deliberately not used to populate Kalshi P(YES).
    cached('outcome_refresh', 60, lambda: refresh_tracked_outcomes(max_checks=30))
    settlement=load_official_model()
    labeled_count=count_official_labeled_markets()
    training_status={'status':'DISABLED'}
    if os.getenv('AUTO_TRAIN_OFFICIAL_SETTLEMENT_MODEL','true').lower() in ('1','true','yes') and labeled_count>=250:
        def _train_official_if_due():
            incumbent=load_official_model()
            trained_n=int(incumbent.get('markets',0)) if incumbent else 0
            if incumbent and labeled_count < trained_n+50:
                return {'status':'CURRENT','markets':trained_n}
            try:
                return {'status':'TRAINED', **train_official_model(min_markets=250)}
            except Exception as exc:
                return {'status':'REJECTED_OR_FAILED','error':str(exc)[:220]}
        training_status=cached('official_settlement_auto_train',300,_train_official_if_due)
        settlement=load_official_model() or settlement
    elif os.getenv('AUTO_TRAIN_OFFICIAL_SETTLEMENT_MODEL','true').lower() in ('1','true','yes'):
        training_status={'status':'COLLECTING_OFFICIAL_LABELS','labeled_markets':labeled_count,'minimum':250}
    target=get_market_target(market)
    # Scan with a settlement probability only when the official CF model is validated.
    # The legacy Binance-feature settlement learner is intentionally not eligible.
    scanner=[]; scanner_errors=[]; official_contexts={}
    scan_markets=markets[:int(os.getenv('SCANNER_MAX_MARKETS','20'))]
    for candidate_market in scan_markets:
        ticker=str(candidate_market.get('ticker',''))
        try:
            official_context=cached('official_features:'+ticker, 5,
                lambda cm=candidate_market: build_official_features(cm))
            official_contexts[ticker]=official_context
            if official_context.get('available'):
                cached('official_persist:'+ticker, 15,
                    lambda cm=candidate_market, oc=official_context: save_official_snapshot(cm, oc))
            official_p_yes=predict_official_probability(settlement, official_context)
            row=cached('scan:'+ticker, max(15,int(os.getenv('SCANNER_CACHE_SECONDS','20'))),
                lambda cm=candidate_market, py=official_p_yes: scan_market(cm, model,
                    confidence_floor=float(os.getenv('MIN_SETTLEMENT_CONFIDENCE','0.55')),
                    gross_edge_floor=float(os.getenv('MIN_GROSS_EDGE','0.025')),
                    max_spread=float(os.getenv('MAX_KALSHI_SPREAD','0.12')),
                    min_seconds_to_close=int(os.getenv('MIN_SECONDS_TO_CLOSE','60')),
                    min_depth=int(os.getenv('MIN_TOP5_DEPTH','0')),
                    contracts=int(os.getenv('EV_CONTRACTS','1')),
                    taker_rate=float(os.getenv('TAKER_FEE_RATE','0.07')),
                    maker_rate=float(os.getenv('MAKER_FEE_RATE','0.0175')),
                    liquidity=os.getenv('LIQUIDITY_ASSUMPTION','taker'),
                    slippage=float(os.getenv('ESTIMATED_SLIPPAGE','0.01')),
                    settlement_probability=py, settlement_model_bundle=None, feature_values=None))
            scanner.append(row)
            # Keep the former Binance proxy journal for historical diagnostics only.
            legacy_row={**row, 'model_p_yes':None, 'model_confidence':None,
                        'yes_net_ev':None, 'no_net_ev':None, 'candidate':'LEGACY JOURNAL ONLY'}
            cached('legacy_persist:'+ticker, 30,
                lambda r=legacy_row: save_market_snapshot(r, feature_snapshot=feature))
        except Exception as exc:
            scanner_errors.append({'ticker':ticker,'error':str(exc)[:180]})
    history_summary, history_outcomes=get_history_summary()
    learning=learning_diagnostics()
    scanner.sort(key=lambda x: x.get('best_net_ev') if x.get('best_net_ev') is not None else -1e9, reverse=True)
    context={'binance_spot':float(model['latest_price']),'target_price':target,'seconds_to_close':close,
      'yes_bid':ob.get('yes_bid'),'yes_ask':ob.get('yes_ask'),'no_bid':ob.get('no_bid'),'no_ask':ob.get('no_ask'),
      'spread':ob.get('spread'),'yes_depth_5':ob.get('yes_depth_5'),'no_depth_5':ob.get('no_depth_5'),'depth_imbalance':ob.get('depth_imbalance')}
    primary_official_context=official_contexts.get(str(market.get('ticker','')), {'available':False,'reason':'No official benchmark context available.'})
    p_yes=predict_official_probability(settlement, primary_official_context)
    primary_scan=next((r for r in scanner if r.get('ticker')==market.get('ticker')), None)
    # The displayed trade gate must never authorize a Kalshi contract from the
    # Binance directional proxy alone. Require the validated official model,
    # scanner EV/liquidity checks, and the existing entry-timing gates.
    # Kalshi settlement YES/NO is the primary call; Binance is never a fallback.
    eth_directional_proxy = combined.get('directional_prediction')
    primary_call = primary_settlement_call(p_yes, labeled_count)
    primary_direction = primary_call['direction']
    primary_probability = primary_call['probability']
    primary_reason = primary_call['reason']
    if p_yes is None:
        combined['trade_status'] = 'WAIT'
        combined.setdefault('trade_wait_reasons', []).append(
            'Official CF settlement probability is unavailable; no Binance fallback is permitted.')
    elif not primary_scan or primary_scan.get('candidate') not in ('YES','NO'):
        combined['trade_status'] = 'WAIT'
        reason=(primary_scan or {}).get('reasons') or 'Official settlement scanner has no validated candidate.'
        combined.setdefault('trade_wait_reasons', []).append(str(reason))
    elif combined.get('trade_status') == 'DIRECTION CONFIRMED':
        combined['trade_status']=f"PAPER CANDIDATE: {primary_scan['candidate']}"
    combined['binance_proxy_direction'] = eth_directional_proxy
    combined['probability_label'] = 'Binance supporting signal only — not the primary Kalshi prediction'
    # Keep the full completed candle series for the frontend chart; no indicator calculations are rewritten.
    chart=candles.tail(240).copy()
    cols=[c for c in ['open_time','open','high','low','close','volume','ema9','ema21','ema50','ema200','bb_upper','bb_mid','bb_lower','macd','macd_signal','macd_hist','rsi','vwap'] if c in chart.columns]
    chart_timeframes={'1m':chart[cols].to_dict(orient='records')}
    # Resample the same completed Binance candles for chart context. Indicators
    # are recalculated with the original engine's canonical indicator routine.
    for label,rule in [('3m','3min'),('5m','5min'),('15m','15min'),('1h','1h')]:
        try:
            indexed=candles.set_index('open_time')
            agg=indexed.resample(rule).agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','close_time':'last'}).dropna(subset=['open','high','low','close']).reset_index()
            enriched=add_indicators(agg).tail(240)
            chart_timeframes[label]=enriched[[c for c in cols if c in enriched.columns]].to_dict(orient='records')
        except Exception:
            chart_timeframes[label]=[]
    settlement_feed = get_feed_snapshot()
    return clean({'settlement_feed': settlement_feed,
      'direction':primary_direction,'direction_probability':primary_probability,
      'primary_prediction_type':'KALSHI_SETTLEMENT_YES_NO',
      'primary_prediction_source':'OFFICIAL_CF_SETTLEMENT_MODEL' if p_yes is not None else 'COLLECTING_OFFICIAL_SETTLEMENT_DATA',
      'primary_prediction_reason':primary_reason,
      'eth_directional_proxy':eth_directional_proxy,
      'binance_proxy_probability':three.get('p_up') if eth_directional_proxy == 'UP' else three.get('p_down') if eth_directional_proxy == 'DOWN' else three.get('p_flat'),
      'p_up':three.get('p_up'),'p_down':three.get('p_down'),'p_flat':three.get('p_flat'),'three_class':three,
      'direction_source':'Official CF Benchmarks settlement model' if p_yes is not None else 'Awaiting validated official settlement model',
      'direction_reason':primary_reason,
      'directional_margin':abs(float(p_yes)-0.5)*2 if p_yes is not None else None,
      'trade_status':combined.get('trade_status'),'trade_wait_reasons':combined.get('trade_wait_reasons',[]),
      'combined':combined,'model':model,'market':market,'orderbook':ob,'kalshi_p_yes':p_yes,
      'kalshi_p_no':(1.0-float(p_yes)) if p_yes is not None else None,
      'kalshi_yes_percent':ob.get('yes_ask'),'kalshi_no_percent':ob.get('no_ask'),
      'target_price':target,'support':levels.get('support'),'resistance':levels.get('resistance'),
      'regime':regime,'timeframes':tfs,'flow':flow_intel,'timing':timing,'flip':flip,
      'cross_asset':cross,'derivatives':derivatives,'news':news,'chart':chart[cols].to_dict(orient='records'),'chart_timeframes':chart_timeframes,
      'market_ticker':market.get('ticker'),'seconds_to_close':close,'model_updated':datetime.now(timezone.utc).isoformat(),
      'official_settlement':primary_official_context,
      'open_market_count':len(markets),'market_scanner':scanner,'scanner_errors':scanner_errors,
      'model_diagnostics':{k:model.get(k) for k in ('holdout_accuracy','holdout_balanced_accuracy','holdout_up_precision','holdout_up_recall','holdout_down_precision','holdout_down_recall','holdout_up_samples','holdout_down_samples','holdout_brier','holdout_log_loss','holdout_ece','reliability_bins','validation_method','coverage','train_samples','calibration_samples','test_samples')},
      'settlement_diagnostics':({k:settlement.get(k) for k in ('markets','fit_markets','calibration_markets','test_markets','test_accuracy','test_balanced_accuracy','test_brier','test_log_loss','baseline_brier','baseline_log_loss','validation_method')} if settlement else None),
      'labeled_settlement_markets':labeled_count,'settlement_training_status':training_status,
      'learning_diagnostics':{k:v for k,v in learning.items() if k!='table'},
      'settlement_history':{**official_history_summary(), 'settled_yes_no':labeled_count},
      'data_health':{'binance':'LIVE' if background.get('status')=='live' else ('CACHED / REFRESHING' if background.get('status')=='cached' else background.get('status','UNKNOWN')),
          'kalshi':'LIVE' if markets else 'UNAVAILABLE','cross_asset':'LIVE' if cross.get('available') else 'UNAVAILABLE',
          'derivatives':'LIVE' if derivatives.get('available') else 'UNAVAILABLE',
          'news':'LIVE' if news.get('available') else 'UNAVAILABLE',
          'model_age_seconds':background.get('age_seconds'),'last_model_success':background.get('last_success'),
          'settlement_model':'OFFICIAL CF MODEL TRAINED' if settlement else 'COLLECTING OFFICIAL CF DATA',
          'cfbenchmarks':'LIVE' if settlement_feed.get('status') == 'live' else settlement_feed.get('status','unavailable')}})

def worker_loop():
    while not STOP.is_set():
        try:
            snap=make_snapshot()
            with LOCK: STATE.update(snapshot=snap,status='live',error=None,updated=time.time(),generation=STATE['generation']+1)
        except Exception as e:
            with LOCK: STATE.update(status='stale' if STATE['snapshot'] else 'unavailable',error=f'{type(e).__name__}: {str(e)[:300]}')
        STOP.wait(int(os.getenv('MARKET_REFRESH_SECONDS','20')))
@app.get('/health')
def health(): return {'ok':True,'service':'kalshi-api','status':STATE['status']}
@app.post('/auth/register')
def register(data:AuthIn,s:Session=Depends(db)):
    # Solo-test mode: allow only the first account until explicitly disabled.
    if os.getenv('ALLOW_PUBLIC_REGISTRATION','false').lower() not in ('1','true','yes') and s.query(User).count() >= 1:
        raise HTTPException(403,'Private testing is enabled. Public registration is disabled.')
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
    token=ws.query_params.get('token','')
    try:
        uid=uid_from(token)
        with SessionLocal() as session:
            if session.get(User,uid) is None:
                await ws.close(code=4401); return
        await ws.accept()
        last_generation=-1
        last_heartbeat=0.0
        while True:
            with LOCK:
                payload={'status':STATE['status'],'error':STATE['error'],'updated':STATE['updated'],
                         'generation':STATE['generation'],'data':STATE['snapshot']}
            now=time.monotonic()
            # Publish only changed snapshots; send a lightweight heartbeat every 15 seconds.
            if payload['generation'] != last_generation or now-last_heartbeat >= 15:
                await ws.send_json(clean(payload))
                last_generation=payload['generation']; last_heartbeat=now
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        return
    except Exception:
        try: await ws.close(code=4401)
        except Exception: pass
