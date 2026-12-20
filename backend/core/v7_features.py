"""V7 research extensions: cross-asset context, market regime, risk and paper trading. No live order placement."""
from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import sqlite3, xml.etree.ElementTree as ET, os
import numpy as np
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parent
DATA_DIR=Path(os.getenv('KALSHI_DATA_DIR',str(ROOT)))
DATA_DIR.mkdir(parents=True,exist_ok=True)
V7_DB=DATA_DIR/'kalshi_eth_v7.sqlite3'
S=requests.Session(); S.headers.update({'User-Agent':'KalshiETH-V7-Research/7.0'})
def _json(url,params=None,timeout=8):
 r=S.get(url,params=params,timeout=timeout); r.raise_for_status(); return r.json()
def fetch_cross_asset_context():
 out={'available':False,'btc_return_1h':np.nan,'btc_return_4h':np.nan,'ethbtc_return_1h':np.nan,'ethbtc_return_4h':np.nan,'eth_btc_corr_24h':np.nan}
 try:
  btc=_json('https://data-api.binance.vision/api/v3/klines',{'symbol':'BTCUSDT','interval':'1m','limit':1500})
  ratio=_json('https://data-api.binance.vision/api/v3/klines',{'symbol':'ETHBTC','interval':'1m','limit':1500})
  def rets(rows): return pd.Series([float(x[4]) for x in rows]).pct_change().dropna()
  b,e=rets(btc),rets(ratio)
  out.update(btc_return_1h=float((1+b.tail(60)).prod()-1),btc_return_4h=float((1+b.tail(240)).prod()-1),ethbtc_return_1h=float((1+e.tail(60)).prod()-1),ethbtc_return_4h=float((1+e.tail(240)).prod()-1),eth_btc_corr_24h=float(b.tail(1440).reset_index(drop=True).corr(e.tail(1440).reset_index(drop=True))))
  out['available']=True
 except Exception as ex: out['error']=str(ex)[:200]
 return out
def fetch_eth_taker_flow():
    """Recent Binance aggregate-trade aggressor flow; a market-order flow proxy."""
    try:
        rows=_json('https://data-api.binance.vision/api/v3/aggTrades',{'symbol':'ETHUSDT','limit':1000})
        buy=sum(float(x['q']) for x in rows if not bool(x['m']))
        sell=sum(float(x['q']) for x in rows if bool(x['m']))
        total=buy+sell
        return {'available':bool(total),'aggressive_buy_volume':buy,'aggressive_sell_volume':sell,
                'taker_delta':buy-sell,'buy_ratio':buy/total if total else np.nan,
                'trades':len(rows)}
    except Exception as ex:
        return {'available':False,'error':str(ex)[:200],'buy_ratio':np.nan,'taker_delta':np.nan}

def fetch_derivatives_context():
 out={'available':False,'funding_rate':np.nan,'open_interest':np.nan,'open_interest_change_pct':np.nan,'liquidation_feed':'Unavailable from public unauthenticated endpoint'}
 try:
  prem=_json('https://fapi.binance.com/fapi/v1/premiumIndex',{'symbol':'ETHUSDT'})
  oi=_json('https://fapi.binance.com/fapi/v1/openInterest',{'symbol':'ETHUSDT'})
  hist=_json('https://fapi.binance.com/futures/data/openInterestHist',{'symbol':'ETHUSDT','period':'5m','limit':13})
  first=float(hist[0]['sumOpenInterest']); last=float(hist[-1]['sumOpenInterest'])
  out.update(available=True,funding_rate=float(prem['lastFundingRate']),open_interest=float(oi['openInterest']),open_interest_change_pct=last/first-1 if first else np.nan)
 except Exception as ex: out['error']=str(ex)[:200]
 return out
def fetch_news_risk():
 feeds=['https://www.coindesk.com/arc/outboundfeeds/rss/','https://cointelegraph.com/rss']
 terms=('hack','exploit','lawsuit','sec ','regulation','ban ',' etf','fed ','fomc','cpi','inflation','war ','sanction','outage','halt','liquidation','bankruptcy','insolvency','emergency')
 items=[]; errors=[]
 for url in feeds:
  try:
   r=S.get(url,timeout=7); r.raise_for_status(); root=ET.fromstring(r.content)
   for n in root.findall('.//item')[:25]:
    title=(n.findtext('title') or '').strip()
    if title: items.append({'title':title,'published':n.findtext('pubDate') or '', 'risk_hits':[t.strip() for t in terms if t in title.lower()], 'source':url.split('/')[2]})
  except Exception as ex: errors.append(str(ex)[:100])
 items=list({x['title']:x for x in items}.values())[:30]; hits=[x for x in items if x['risk_hits']]
 return {'available':bool(items),'headlines':items,'risk_headlines':hits,'risk_level':'UNAVAILABLE' if not items else 'ELEVATED' if len(hits)>=2 else 'WATCH' if hits else 'NORMAL','errors':errors}
def classify_regime(candles):
 c=candles.close.astype(float); lr=np.log(c).diff(); vol=float(lr.tail(60).std()*np.sqrt(60)) if len(lr.dropna())>=60 else np.nan
 e9=float(c.ewm(span=9,adjust=False).mean().iloc[-1]); e21=float(c.ewm(span=21,adjust=False).mean().iloc[-1]); e50=float(c.ewm(span=50,adjust=False).mean().iloc[-1]); move=float(c.iloc[-1]/c.iloc[-61]-1) if len(c)>61 else 0
 strength=abs(move)/(vol+1e-9) if np.isfinite(vol) else 0
 regime='VOLATILITY SPIKE' if np.isfinite(vol) and vol>.004 else 'UPTREND' if strength>1.3 and e9>e21>e50 else 'DOWNTREND' if strength>1.3 and e9<e21<e50 else 'RANGE / SIDEWAYS' if abs(move)<max(.001,vol*.45 if np.isfinite(vol) else .001) else 'TRANSITION'
 return {'regime':regime,'return_1h':move,'realized_vol_1h':vol,'trend_strength':strength}
def support_resistance(candles,window=120):
 d=candles.tail(window); p=float(d.close.iloc[-1]); s=float(d.low.quantile(.10)); r=float(d.high.quantile(.90))
 near_s=(p-s)/p<.0025; near_r=(r-p)/p<.0025
 rev='POTENTIAL BULLISH REVERSAL' if near_s and d.close.iloc[-1]>d.open.iloc[-1] else 'POTENTIAL BEARISH REVERSAL' if near_r and d.close.iloc[-1]<d.open.iloc[-1] else 'NO CLEAR REVERSAL'
 return {'support':s,'resistance':r,'reversal':rev}
def init_v7_db():
 with sqlite3.connect(V7_DB) as c:
  c.execute('''CREATE TABLE IF NOT EXISTS paper_trades(id INTEGER PRIMARY KEY AUTOINCREMENT,ticker TEXT UNIQUE,opened_at TEXT,side TEXT,entry_price REAL,contracts INTEGER,fee REAL,slippage REAL,status TEXT DEFAULT 'OPEN',result TEXT,pnl REAL,resolved_at TEXT)''')
  c.execute('''CREATE TABLE IF NOT EXISTS model_audit(id INTEGER PRIMARY KEY AUTOINCREMENT,created_at TEXT,model_name TEXT,metrics_json TEXT,activated INTEGER,note TEXT)''')
def _consecutive_losses(df):
 n=0
 for v in df.sort_values('resolved_at',ascending=False).pnl.tolist():
  if v<=0:n+=1
  else:break
 return n
def paper_stats():
 init_v7_db()
 with sqlite3.connect(V7_DB) as c: df=pd.read_sql_query('SELECT * FROM paper_trades ORDER BY id DESC',c)
 settled=df[df.status=='SETTLED'] if not df.empty else df; daily=settled[settled.resolved_at.fillna('').str[:10]==datetime.now(timezone.utc).date().isoformat()] if not settled.empty else settled
 return {'trades':df,'settled':len(settled),'open':int((df.status=='OPEN').sum()) if not df.empty else 0,'wins':int((settled.pnl>0).sum()) if not settled.empty else 0,'losses':int((settled.pnl<=0).sum()) if not settled.empty else 0,'win_rate':float((settled.pnl>0).mean()) if not settled.empty else np.nan,'total_pnl':float(settled.pnl.fillna(0).sum()) if not settled.empty else 0.,'daily_pnl':float(daily.pnl.fillna(0).sum()) if not daily.empty else 0.,'consecutive_losses':_consecutive_losses(settled)}
def risk_status(max_daily_loss=25.,max_consecutive_losses=4,max_open_positions=5):
 s=paper_stats(); reasons=[]
 if s['open']>=int(max_open_positions):reasons.append('maximum concurrent paper positions reached')
 if s['daily_pnl']<=-abs(max_daily_loss):reasons.append('daily paper loss limit reached')
 if s['consecutive_losses']>=max_consecutive_losses:reasons.append('consecutive-loss limit reached')
 return {'allowed':not reasons,'reasons':reasons,'daily_pnl':s['daily_pnl'],'consecutive_losses':s['consecutive_losses']}
def record_paper_candidate(row,contracts=1,fee_rate=.07,slippage=.01,max_open_positions=5):
 side=row.get('candidate'); price=row.get('yes_ask') if side=='YES' else row.get('no_ask') if side=='NO' else None
 if price is None or not np.isfinite(float(price)) or not 0<float(price)<1:return False
 if paper_stats()['open'] >= int(max_open_positions): return False
 fee=round(float(fee_rate)*int(contracts)*float(price)*(1-float(price)),4); init_v7_db()
 with sqlite3.connect(V7_DB) as c:
  c.execute("INSERT OR IGNORE INTO paper_trades(ticker,opened_at,side,entry_price,contracts,fee,slippage,status) VALUES(?,?,?,?,?,?,?,'OPEN')",(row.get('ticker'),datetime.now(timezone.utc).isoformat(),side,float(price),int(contracts),fee,float(slippage)))
  return c.total_changes>0
def settle_paper_trades(outcomes):
 if outcomes is None or outcomes.empty:return 0
 init_v7_db(); count=0
 with sqlite3.connect(V7_DB) as c:
  for _,o in outcomes.iterrows():
   result=str(o.get('result','')).lower()
   if result not in ('yes','no'):continue
   trade=c.execute("SELECT side,entry_price,contracts,fee,slippage FROM paper_trades WHERE ticker=? AND status='OPEN'",(o.get('ticker'),)).fetchone()
   if not trade:continue
   side,price,n,fee,slip=trade; pnl=(n*(1-price) if side.lower()==result else -n*price)-fee-n*slip
   c.execute("UPDATE paper_trades SET status='SETTLED',result=?,pnl=?,resolved_at=? WHERE ticker=?",(result,pnl,datetime.now(timezone.utc).isoformat(),o.get('ticker')));count+=1
 return count
def audit_model(metrics,activated,note=''):
 init_v7_db()
 with sqlite3.connect(V7_DB) as c:c.execute('INSERT INTO model_audit(created_at,model_name,metrics_json,activated,note) VALUES(?,?,?,?,?)',(datetime.now(timezone.utc).isoformat(),'Kalshi settlement model',str(metrics),int(bool(activated)),note))
