from __future__ import annotations
from datetime import datetime, timezone
import time
import requests
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, precision_score

BINANCE_URLS = ["https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines"]
KALSHI_BASES = ["https://external-api.kalshi.com/trade-api/v2", "https://api.elections.kalshi.com/trade-api/v2"]
FEATURES = ["ret_1","ret_3","ret_5","ret_15","volatility_5","volatility_15","rsi","macd_pct","macd_hist_pct","ema_gap_pct","bb_position","volume_ratio","range_pct","body_pct","hour_sin","hour_cos"]
SESSION = requests.Session()
SESSION.headers.update({"User-Agent":"Kalshi-ETH-15m-Research-V4/4.0"})

def _get(url, params=None, timeout=20):
    r=SESSION.get(url,params=params,timeout=timeout)
    if r.status_code == 429:
        time.sleep(1.2)
        r=SESSION.get(url,params=params,timeout=timeout)
    r.raise_for_status()
    return r.json()

def _kalshi(path, params=None):
    errors=[]
    for base in KALSHI_BASES:
        try: return _get(base+path,params)
        except Exception as e: errors.append(f"{base}: {e}")
    raise RuntimeError("Kalshi API request failed: "+" | ".join(errors))

def get_eth_history(days=14):
    days=int(np.clip(days,2,30))
    end=int(datetime.now(timezone.utc).timestamp()*1000); start=end-days*86400000
    rows=[]; last_error=None
    for base in BINANCE_URLS:
        try:
            cursor=start; rows=[]
            while cursor<end:
                batch=_get(base,{"symbol":"ETHUSDT","interval":"1m","startTime":cursor,"endTime":end,"limit":1000})
                if not batch: break
                rows.extend(batch); nxt=int(batch[-1][0])+60000
                if nxt<=cursor: break
                cursor=nxt; time.sleep(.08)
            if rows: break
        except Exception as e: last_error=e; rows=[]
    if not rows: raise RuntimeError(f"Could not retrieve Binance ETH history: {last_error}")
    cols=["open_time","open","high","low","close","volume","close_time","quote_volume","trades","taker_buy_base","taker_buy_quote","ignore"]
    df=pd.DataFrame(rows,columns=cols).drop_duplicates("open_time")
    for c in ["open","high","low","close","volume"]: df[c]=pd.to_numeric(df[c],errors="coerce")
    df["open_time"]=pd.to_datetime(df["open_time"],unit="ms",utc=True)
    df["close_time"]=pd.to_datetime(df["close_time"],unit="ms",utc=True)
    df=df[df.close_time<pd.Timestamp.now(tz="UTC")].sort_values("open_time").reset_index(drop=True)
    if len(df)<1500: raise ValueError(f"Only {len(df)} completed candles available; 1,500 required.")
    return add_indicators(df)

def add_indicators(df):
    df=df.copy(); c=df.close
    df["ema9"]=c.ewm(span=9,adjust=False).mean(); df["ema21"]=c.ewm(span=21,adjust=False).mean()
    e12=c.ewm(span=12,adjust=False).mean(); e26=c.ewm(span=26,adjust=False).mean()
    df["macd"]=e12-e26; df["macd_signal"]=df.macd.ewm(span=9,adjust=False).mean(); df["macd_hist"]=df.macd-df.macd_signal
    d=c.diff(); g=d.clip(lower=0).ewm(alpha=1/14,adjust=False,min_periods=14).mean(); l=(-d.clip(upper=0)).ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    df["rsi"]=(100-100/(1+g/l.replace(0,np.nan))).fillna(50)
    df["bb_mid"]=c.rolling(20).mean(); sd=c.rolling(20).std(ddof=0)
    df["bb_upper"]=df.bb_mid+2*sd; df["bb_lower"]=df.bb_mid-2*sd
    df["vol_sma20"]=df.volume.rolling(20).mean(); df["vol_ratio"]=df.volume/df.vol_sma20.replace(0,np.nan)
    return df

def make_features(df):
    x=pd.DataFrame(index=df.index); c=df.close
    for n in [1,3,5,15]: x[f"ret_{n}"]=c.pct_change(n)
    lr=np.log(c).diff(); x["volatility_5"]=lr.rolling(5).std(); x["volatility_15"]=lr.rolling(15).std()
    x["rsi"]=(df.rsi-50)/50; x["macd_pct"]=df.macd/c; x["macd_hist_pct"]=df.macd_hist/c
    x["ema_gap_pct"]=(df.ema9-df.ema21)/c; width=(df.bb_upper-df.bb_lower).replace(0,np.nan)
    x["bb_position"]=(c-df.bb_lower)/width; x["volume_ratio"]=df.vol_ratio.clip(0,10)
    x["range_pct"]=(df.high-df.low)/c; x["body_pct"]=(df.close-df.open)/df.open
    minute=df.open_time.dt.hour*60+df.open_time.dt.minute
    x["hour_sin"]=np.sin(2*np.pi*minute/1440); x["hour_cos"]=np.cos(2*np.pi*minute/1440)
    return x[FEATURES].replace([np.inf,-np.inf],np.nan)

def build_training_set(df,horizon=15):
    f=make_features(df); future=df.close.shift(-horizon)/df.close-1; floor=.00015
    y=pd.Series(np.where(future>floor,1,np.where(future< -floor,0,np.nan)),index=df.index)
    d=f.copy(); d["target"]=y; d["future_return"]=future
    return d.dropna(subset=FEATURES+["target","future_return"])

def train_and_evaluate(df,horizon=15,confidence=.60):
    data=build_training_set(df,horizon)
    if len(data)<800 or data.target.nunique()<2: raise ValueError(f"Not enough usable training examples ({len(data)}).")
    split=int(len(df)*.8); train=data[data.index<max(0,split-horizon)]; test=data[data.index>=split]
    if len(train)<500 or len(test)<100 or train.target.nunique()<2: raise ValueError("Insufficient samples after chronological holdout.")
    model=Pipeline([("scale",StandardScaler()),("logit",LogisticRegression(C=.25,max_iter=1500,class_weight="balanced"))])
    model.fit(train[FEATURES],train.target.astype(int)); probs=model.predict_proba(test[FEATURES])[:,1]
    pred=(probs>=.5).astype(int); actual=test.target.astype(int).to_numpy()
    active=(probs>=confidence)|(probs<=1-confidence)
    cur=make_features(df).iloc[[-1]][FEATURES]
    if cur.isna().any(axis=None): raise ValueError("Latest candle lacks complete features.")
    p=float(model.predict_proba(cur)[0,1])
    return {"p_up":p,"signal":"UP" if p>=confidence else "DOWN" if p<=1-confidence else "NO TRADE",
      "n_samples":len(data),"train_samples":len(train),"test_samples":len(test),
      "holdout_accuracy":accuracy_score(actual,pred),"holdout_balanced_accuracy":balanced_accuracy_score(actual,pred),
      "holdout_brier":brier_score_loss(actual,probs),"coverage":active.mean(),
      "selective_accuracy":accuracy_score(actual[active],pred[active]) if active.any() else np.nan,
      "latest_candle":df.iloc[-1].close_time,"latest_price":float(df.iloc[-1].close),
      "rsi":float(df.iloc[-1].rsi),"ema9":float(df.iloc[-1].ema9),"ema21":float(df.iloc[-1].ema21),
      "macd":float(df.iloc[-1].macd),"volume_ratio":float(df.iloc[-1].vol_ratio) if pd.notna(df.iloc[-1].vol_ratio) else np.nan}

def get_open_eth_markets(limit=100):
    payload=_kalshi("/markets",{"series_ticker":"KXETH15M","status":"open","limit":limit})
    markets=payload.get("markets",[])
    return sorted(markets,key=lambda m:m.get("close_time","9999"))

def get_market(ticker):
    return _kalshi(f"/markets/{ticker}").get("market",{})

def get_orderbook(ticker,depth=10):
    payload=_kalshi(f"/markets/{ticker}/orderbook",{"depth":depth})
    return payload.get("orderbook",payload.get("orderbook_fp",{}))

def _levels(book,side):
    """Normalize legacy cent levels and current Kalshi fixed-point dollar levels.

    Kalshi's current orderbook_fp uses yes_dollars/no_dollars and returns
    levels in ascending price order.  Best bid is therefore the last level.
    """
    book = book or {}
    arr = book.get(f"{side}_dollars", book.get(side, [])) or []
    out=[]
    for row in arr:
        try:
            price,size=row[0],row[1]
            p=float(price)
            # Legacy orderbook prices are integer cents; fixed-point prices
            # are dollar strings in [0, 1].
            p=p/100 if p>1 else p
            q=float(size)
            if 0 < p < 1 and q > 0:
                out.append((p,q))
        except (TypeError,ValueError,IndexError):
            continue
    # Descending order makes index zero the best bid for either API schema.
    return sorted(out,key=lambda x:x[0],reverse=True)

def analyze_orderbook(book):
    yes=_levels(book,"yes"); no=_levels(book,"no")
    yb=yes[0][0] if yes else np.nan; nb=no[0][0] if no else np.nan
    # A NO bid at n implies YES ask at 1-n.
    ya=1-nb if np.isfinite(nb) else np.nan
    spread=ya-yb if np.isfinite(ya) and np.isfinite(yb) else np.nan
    ydepth=sum(s for _,s in yes[:5]); ndepth=sum(s for _,s in no[:5])
    imbalance=(ydepth-ndepth)/(ydepth+ndepth) if ydepth+ndepth else np.nan
    mid=(yb+ya)/2 if np.isfinite(yb) and np.isfinite(ya) else yb
    return {"yes_bid":yb,"yes_ask":ya,"mid":mid,"spread":spread,"yes_depth_5":ydepth,"no_depth_5":ndepth,"depth_imbalance":imbalance,"yes_levels":yes,"no_levels":no}

def get_recent_trades(ticker,limit=100):
    return _kalshi("/markets/trades",{"ticker":ticker,"limit":limit}).get("trades",[])

def get_market_candles(ticker,series="KXETH15M",minutes=180):
    now=int(datetime.now(timezone.utc).timestamp()); start=now-minutes*60
    return _kalshi(f"/series/{series}/markets/{ticker}/candlesticks",{"start_ts":start,"end_ts":now,"period_interval":1}).get("candlesticks",[])

def seconds_to_close(market):
    raw=market.get("close_time")
    if not raw: return None
    try: return (datetime.fromisoformat(raw.replace("Z","+00:00"))-datetime.now(timezone.utc)).total_seconds()
    except ValueError: return None

def fmt_price(v):
    try: return f"${float(v):,.2f}"
    except (TypeError,ValueError): return "—"
