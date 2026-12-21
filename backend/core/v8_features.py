"""V8 prediction, execution simulation and post-settlement learning helpers.
Research-only: no live order placement. All models use chronological splits.
"""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import json, sqlite3, os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.linear_model import LogisticRegression

ROOT=Path(__file__).resolve().parent
DATA_DIR=Path(os.getenv('KALSHI_DATA_DIR',str(ROOT)))
DATA_DIR.mkdir(parents=True,exist_ok=True)
V8_DB=DATA_DIR/'kalshi_eth_v8.sqlite3'


def _db():
    with sqlite3.connect(V8_DB) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS prediction_journal(
          ticker TEXT PRIMARY KEY, captured_at TEXT, direction TEXT, p_up REAL, p_down REAL,
          p_flat REAL, regime TEXT, flow_score REAL, entry_score REAL, context_json TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS mistake_analysis(
          ticker TEXT PRIMARY KEY, analyzed_at TEXT, predicted_direction TEXT, actual_result TEXT,
          correct INTEGER, regime TEXT, flow_score REAL, entry_score REAL, diagnosis TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS execution_fills(
          id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT, side TEXT, requested INTEGER,
          filled INTEGER, avg_price REAL, unfilled INTEGER, reason TEXT, created_at TEXT)''')


def three_class_prediction(candles, horizon=15, neutral_band=0.00025):
    """Train a calibrated 3-way UP/DOWN/FLAT proxy with chronological partitions."""
    from engine import make_features
    f=make_features(candles)
    future=candles.close.shift(-int(horizon))/candles.close-1
    vol=np.log(candles.close).diff().rolling(30).std().fillna(0)
    band=np.maximum(float(neutral_band), vol*np.sqrt(int(horizon))*0.35)
    y=np.where(future>band,2,np.where(future < -band,0,1)) # DOWN, FLAT, UP
    data=f.copy(); data['target']=y; data['future']=future
    data=data.replace([np.inf,-np.inf],np.nan).dropna(subset=list(f.columns)+['target','future'])
    if len(data)<600 or data.target.nunique()<3:
        return {'available':False,'reason':f'Need 600+ examples containing all 3 classes; found {len(data)} rows / {data.target.nunique()} classes.'}
    n=len(data); fit_end=int(n*.65); cal_end=int(n*.82)
    fit=data.iloc[:max(0,fit_end-int(horizon))]; cal=data.iloc[fit_end:max(fit_end,cal_end-int(horizon))]; test=data.iloc[cal_end:]
    if len(fit)<350 or len(cal)<60 or len(test)<80 or any(x.target.nunique()<3 for x in (fit,cal,test)):
        return {'available':False,'reason':'Insufficient representation of all 3 classes across chronological fit, calibration and test blocks.'}
    model=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),
      ('ensemble',VotingClassifier(estimators=[
        ('rf',RandomForestClassifier(n_estimators=180,min_samples_leaf=5,max_features='sqrt',class_weight='balanced_subsample',random_state=31,n_jobs=-1)),
        ('extra',ExtraTreesClassifier(n_estimators=180,min_samples_leaf=5,max_features='sqrt',class_weight='balanced',random_state=32,n_jobs=-1)),
        ('gb',HistGradientBoostingClassifier(max_iter=120,learning_rate=.045,max_leaf_nodes=15,l2_regularization=1.0,random_state=33))], voting='soft'))])
    model.fit(fit[f.columns],fit.target.astype(int))
    def logits(frame):
        raw=np.clip(model.predict_proba(frame[f.columns]),1e-5,1-1e-5)
        return np.log(raw)
    # Multinomial calibration is trained on a distinct chronological block.
    calibrator=LogisticRegression(C=1.0,max_iter=1200).fit(logits(cal),cal.target.astype(int))
    probs=calibrator.predict_proba(logits(test)); pred=calibrator.classes_[np.argmax(probs,axis=1)]; actual=test.target.astype(int)
    latest_raw=np.clip(model.predict_proba(f.iloc[[-1]])[0],1e-5,1-1e-5)
    latest=calibrator.predict_proba(np.log(latest_raw).reshape(1,-1))[0]
    class_probs={int(k):float(v) for k,v in zip(calibrator.classes_,latest)}
    names={0:'DOWN',1:'FLAT',2:'UP'}
    # Locked-test probability diagnostics: multiclass Brier, confidence calibration,
    # and regime slices. Regime cutoffs are learned from the fit block only.
    onehot=np.eye(3,dtype=float)[actual.to_numpy()]
    multiclass_brier=float(np.mean(np.sum((probs-onehot)**2,axis=1)))
    confidence=probs.max(axis=1); correct=(pred==actual.to_numpy()).astype(float)
    ece=0.0; reliability=[]
    edges=np.linspace(0.0,1.0,6)
    for bi in range(len(edges)-1):
        mask=(confidence>=edges[bi]) & ((confidence<edges[bi+1]) if bi<len(edges)-2 else (confidence<=edges[bi+1]))
        if mask.any():
            conf=float(confidence[mask].mean()); acc=float(correct[mask].mean()); count=int(mask.sum())
            ece += count/len(confidence)*abs(acc-conf)
            reliability.append({'bin':f'{edges[bi]:.1f}-{edges[bi+1]:.1f}','count':count,'mean_confidence':conf,'accuracy':acc})
    vol_cut=float(fit['volatility_15'].quantile(.75)) if 'volatility_15' in fit else np.nan
    adx_cut=20.0
    regime_masks={
      'HIGH VOLATILITY':(test['volatility_15']>=vol_cut) if np.isfinite(vol_cut) else pd.Series(False,index=test.index),
      'TRENDING':(test['adx']>=adx_cut) if 'adx' in test else pd.Series(False,index=test.index),
    }
    regime_masks['RANGE / OTHER']=~(regime_masks['HIGH VOLATILITY']|regime_masks['TRENDING'])
    regime_metrics={}
    for regime_name,mask in regime_masks.items():
        if int(mask.sum())>=20:
            ix=np.asarray(mask)
            regime_metrics[regime_name]={'samples':int(mask.sum()),'balanced_accuracy':float(balanced_accuracy_score(actual.iloc[ix],pred[ix])),
              'log_loss':float(log_loss(actual.iloc[ix],probs[ix],labels=[0,1,2]))}
    top=max(class_probs,key=class_probs.get)
    # Abstain when no class has a majority or directional probabilities are too close.
    if max(class_probs.values()) < .50 or abs(class_probs.get(2,0)-class_probs.get(0,0)) < .08:
        direction='FLAT'
    else:
        direction=names[top]
    return {'available':True,'direction':direction,'p_down':class_probs.get(0,0.),'p_flat':class_probs.get(1,0.),'p_up':class_probs.get(2,0.),
      'test_accuracy':float(accuracy_score(actual,pred)),'test_balanced_accuracy':float(balanced_accuracy_score(actual,pred)),
      'test_log_loss':float(log_loss(actual,probs,labels=[0,1,2])), 'test_multiclass_brier':multiclass_brier,
      'test_ece':float(ece),'reliability_bins':reliability,'regime_metrics':regime_metrics,
      'validation_method':'purged chronological fit/calibration/locked-test with horizon embargoes',
      'regime_volatility_cutoff':vol_cut,'test_samples':int(len(test)),
      'train_samples':int(len(fit)),'calibration_samples':int(len(cal)),
      'model':'RF + ExtraTrees + HistGradientBoosting soft-vote + multinomial calibration',
      'classes':names}


def order_flow_intelligence(flow, orderbook, candles):
    """Combine independent short-horizon flow/depth signals; unavailable stays unavailable."""
    parts=[]; details={}
    ratio=flow.get('buy_ratio',np.nan) if flow else np.nan
    if pd.notna(ratio):
        s=float(np.clip((float(ratio)-.5)*4,-1,1)); parts.append(s); details['aggressor_flow']=s
    imb=orderbook.get('weighted_depth_imbalance',np.nan) if orderbook else np.nan
    if pd.notna(imb):
        s=float(np.clip(float(imb),-1,1)); parts.append(s); details['weighted_depth']=s
    if len(candles)>=4:
        rets=candles.close.pct_change().tail(3).dropna()
        if len(rets):
            s=float(np.clip(rets.sum()/0.0015,-1,1)); parts.append(s); details['price_impulse']=s
    if not parts: return {'available':False,'score':np.nan,'label':'UNAVAILABLE','components':details}
    score=float(np.mean(parts)); label='BUY PRESSURE' if score>.18 else 'SELL PRESSURE' if score<-.18 else 'BALANCED'
    return {'available':True,'score':score,'label':label,'components':details}


def entry_timing(candles, direction, flow_score=np.nan, seconds_remaining=None):
    """Conservative timing score; it can veto entries but cannot create a trade."""
    if direction not in ('UP','DOWN') or len(candles)<25:
        return {'score':0.,'status':'WAIT','reasons':['no directional signal or insufficient candles']}
    d=candles.iloc[-1]; prev=candles.iloc[-2]
    sign=1 if direction=='UP' else -1; reasons=[]; votes=[]
    momentum=float(d.close/ candles.close.iloc[-4]-1)
    aligned=momentum*sign>0; votes.append(aligned)
    if not aligned: reasons.append('short-term momentum opposes direction')
    ema_aligned=(d.ema9>d.ema21) if sign>0 else (d.ema9<d.ema21)
    votes.append(bool(ema_aligned))
    if not ema_aligned: reasons.append('EMA 9/21 timing not aligned')
    candle_aligned=(d.close>d.open) if sign>0 else (d.close<d.open)
    votes.append(bool(candle_aligned))
    if not candle_aligned: reasons.append('latest completed candle opposes direction')
    if np.isfinite(flow_score):
        flow_aligned=float(flow_score)*sign>-.05; votes.append(flow_aligned)
        if not flow_aligned: reasons.append('order flow conflicts with entry direction')
    if seconds_remaining is not None and float(seconds_remaining)<45:
        votes.append(False); reasons.append('less than 45 seconds remain')
    score=float(np.mean(votes)) if votes else 0.
    return {'score':score,'status':'CONFIRMED' if score>=.75 and len(votes)>=3 else 'WAIT','reasons':reasons,
      'momentum_3m':momentum,'votes':len(votes),'passed':int(sum(votes))}


def simulate_depth_fill(book, side, requested, slippage=0.0):
    """Consume displayed asks by level; reports partial/no fill instead of assuming full size."""
    requested=max(1,int(requested)); side=str(side).lower()
    # Kalshi exposes bids on both sides. A buy ask consumes the opposite-side bids.
    opposite='no' if side=='yes' else 'yes'
    book = book or {}
    levels=book.get(f"{opposite}_dollars", book.get(opposite,[])) or []
    # Kalshi returns price levels ascending; consume the best (highest) bid first.
    normalized=[]
    for level in levels:
        try:
            bid=float(level[0]); bid=bid/100.0 if bid>1 else bid
            qty=max(0,int(float(level[1])))
            if 0 < bid < 1 and qty > 0:
                normalized.append((bid,qty))
        except (TypeError,ValueError,IndexError):
            continue
    normalized.sort(key=lambda x:x[0], reverse=True)
    remaining=requested; cost=0.; filled=0
    for bid, qty in normalized:
        try:
            price=(1.0-bid)+float(slippage)
        except Exception:
            continue
        take=min(remaining,qty)
        if take and 0<price<1:
            cost += take*price; filled += take; remaining -= take
        if remaining<=0: break
    avg=cost/filled if filled else np.nan
    reason='filled' if remaining==0 else 'partial displayed depth' if filled else 'no executable displayed depth'
    _db()
    return {'requested':requested,'filled':filled,'unfilled':remaining,'avg_price':avg,'reason':reason}


def journal_prediction(ticker, prediction, regime, flow, timing, context=None):
    _db(); direction=prediction.get('direction','UNKNOWN')
    if direction not in ('YES','NO'): return
    with sqlite3.connect(V8_DB) as c:
        c.execute('''INSERT OR REPLACE INTO prediction_journal VALUES(?,?,?,?,?,?,?,?,?,?)''',
          (ticker,datetime.now(timezone.utc).isoformat(),direction,prediction.get('p_up'),prediction.get('p_down'),prediction.get('p_flat'),
           regime,flow.get('score') if flow else None,timing.get('score') if timing else None,json.dumps(context or {},default=str)))


def analyze_settled_mistakes(outcomes):
    """Join our recorded directional forecast to official binary settlement outcomes."""
    if outcomes is None or outcomes.empty: return 0
    _db(); count=0
    with sqlite3.connect(V8_DB) as c:
        for _,o in outcomes.iterrows():
            ticker=str(o.get('ticker','')); result=str(o.get('result','')).lower()
            if result not in ('yes','no'): continue
            row=c.execute('SELECT direction,regime,flow_score,entry_score FROM prediction_journal WHERE ticker=?',(ticker,)).fetchone()
            if not row: continue
            direction,regime,flow_score,entry_score=row
            actual=result.upper()
            correct=int(direction==actual)
            causes=[]
            if not correct:
                if regime in ('RANGE / SIDEWAYS','TRANSITION'): causes.append('choppy_or_transition_regime')
                if flow_score is not None and ((actual=='YES' and flow_score<0) or (actual=='NO' and flow_score>0)): causes.append('flow_disagreement')
                if entry_score is not None and entry_score<.75: causes.append('weak_entry_timing')
                if not causes: causes.append('unclassified_model_or_market_move')
            c.execute('INSERT OR REPLACE INTO mistake_analysis VALUES(?,?,?,?,?,?,?,?,?)',
              (ticker,datetime.now(timezone.utc).isoformat(),direction,result,correct,regime,flow_score,entry_score,','.join(causes) if causes else 'correct_prediction'))
            count+=1
    return count


def learning_diagnostics():
    _db()
    with sqlite3.connect(V8_DB) as c:
        df=pd.read_sql_query('SELECT * FROM mistake_analysis',c)
    if df.empty: return {'analyzed':0,'accuracy':np.nan,'diagnoses':{}}
    return {'analyzed':len(df),'accuracy':float(df.correct.mean()),'diagnoses':df.diagnosis.value_counts().to_dict(),'table':df}


def record_execution_audit(ticker, side, fill):
    _db()
    with sqlite3.connect(V8_DB) as c:
        c.execute('INSERT INTO execution_fills(ticker,side,requested,filled,avg_price,unfilled,reason,created_at) VALUES(?,?,?,?,?,?,?,?)',
          (ticker,side,int(fill['requested']),int(fill['filled']),fill.get('avg_price'),int(fill['unfilled']),fill.get('reason',''),datetime.now(timezone.utc).isoformat()))
