from __future__ import annotations
from datetime import datetime, timezone
import time
import json
import os
import joblib
import requests
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, precision_score, recall_score, log_loss
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier

BINANCE_URLS = ["https://data-api.binance.vision/api/v3/klines", "https://api.binance.com/api/v3/klines"]
KALSHI_BASES = ["https://external-api.kalshi.com/trade-api/v2", "https://api.elections.kalshi.com/trade-api/v2"]
FEATURES = ["ret_1","ret_3","ret_5","ret_15","volatility_5","volatility_15","rsi","macd_pct","macd_hist_pct","ema_gap_pct","ema50_gap_pct","ema200_gap_pct","vwap_gap_pct","bb_position","bb_width_pct","volume_ratio","atr_pct","adx","stoch_rsi","obv_slope","roc_5","roc_10","range_pct","body_pct","taker_buy_ratio","hour_sin","hour_cos"]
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
    """Calculate trend, momentum, volatility and volume indicators on completed candles."""
    df = df.copy()
    c, h, lo, o, v = df.close, df.high, df.low, df.open, df.volume
    for span in (9, 21, 50, 200):
        df[f"ema{span}"] = c.ewm(span=span, adjust=False).mean()

    # Session VWAP (UTC day); reset each UTC trading day.
    typical = (h + lo + c) / 3.0
    day_key = df.open_time.dt.floor("D")
    pv = typical * v
    df["vwap"] = pv.groupby(day_key).cumsum() / v.groupby(day_key).cumsum().replace(0, np.nan)

    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = e12 - e26
    df["macd_signal"] = df.macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df.macd - df.macd_signal

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(50)
    rsi_min, rsi_max = df.rsi.rolling(14).min(), df.rsi.rolling(14).max()
    df["stoch_rsi"] = ((df.rsi-rsi_min)/(rsi_max-rsi_min).replace(0,np.nan)*100).fillna(50)

    df["bb_mid"] = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    df["bb_upper"], df["bb_lower"] = df.bb_mid + 2*sd, df.bb_mid - 2*sd
    df["bb_width_pct"] = (df.bb_upper-df.bb_lower)/c

    prev_close = c.shift(1)
    tr = pd.concat([(h-lo), (h-prev_close).abs(), (lo-prev_close).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    up_move, down_move = h.diff(), -lo.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr_safe = df.atr.replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_safe
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr_safe
    dx = 100 * (plus_di-minus_di).abs()/(plus_di+minus_di).replace(0,np.nan)
    df["adx"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean().fillna(0)

    df["vol_sma20"] = v.rolling(20).mean()
    df["vol_ratio"] = v/df.vol_sma20.replace(0,np.nan)
    direction = np.sign(c.diff()).fillna(0)
    df["obv"] = (direction*v).cumsum()
    df["obv_slope"] = df.obv.diff(5)/(df.vol_sma20.rolling(5).sum().replace(0,np.nan))
    df["roc5"], df["roc10"] = c.pct_change(5), c.pct_change(10)
    if "taker_buy_base" in df:
        df["taker_buy_ratio"] = pd.to_numeric(df.taker_buy_base, errors="coerce") / v.replace(0,np.nan)
    else:
        df["taker_buy_ratio"] = np.nan
    return df


def make_features(df):
    x = pd.DataFrame(index=df.index)
    c = df.close
    for n in [1,3,5,15]:
        x[f"ret_{n}"] = c.pct_change(n)
    lr = np.log(c).diff()
    x["volatility_5"], x["volatility_15"] = lr.rolling(5).std(), lr.rolling(15).std()
    x["rsi"] = (df.rsi-50)/50
    x["macd_pct"], x["macd_hist_pct"] = df.macd/c, df.macd_hist/c
    x["ema_gap_pct"] = (df.ema9-df.ema21)/c
    x["ema50_gap_pct"], x["ema200_gap_pct"] = (df.ema21-df.ema50)/c, (df.ema50-df.ema200)/c
    x["vwap_gap_pct"] = (c-df.vwap)/c
    width = (df.bb_upper-df.bb_lower).replace(0,np.nan)
    x["bb_position"], x["bb_width_pct"] = (c-df.bb_lower)/width, df.bb_width_pct
    x["volume_ratio"] = df.vol_ratio.clip(0,10)
    x["atr_pct"], x["adx"] = df.atr/c, df.adx
    x["stoch_rsi"] = (df.stoch_rsi-50)/50
    x["obv_slope"] = df.obv_slope
    x["roc_5"], x["roc_10"] = df.roc5, df.roc10
    x["range_pct"], x["body_pct"] = (df.high-df.low)/c, (df.close-df.open)/df.open
    x["taker_buy_ratio"] = df.taker_buy_ratio
    minute = df.open_time.dt.hour*60 + df.open_time.dt.minute
    x["hour_sin"], x["hour_cos"] = np.sin(2*np.pi*minute/1440), np.cos(2*np.pi*minute/1440)
    return x[FEATURES].replace([np.inf,-np.inf],np.nan)

def build_training_set(df,horizon=15,neutral_band=0.00015,volatility_multiplier=0.35):
    """Create direction labels with a volatility-aware neutral zone.

    The threshold uses only information available at the prediction candle;
    the future return is used exclusively as the label.
    """
    horizon=max(1,int(horizon))
    f=make_features(df)
    future=df.close.shift(-horizon)/df.close-1
    realized_vol=np.log(df.close).diff().rolling(30,min_periods=15).std()
    dynamic_band=np.maximum(float(neutral_band), realized_vol*np.sqrt(horizon)*float(volatility_multiplier))
    y=pd.Series(np.where(future>dynamic_band,1,np.where(future < -dynamic_band,0,np.nan)),index=df.index)
    d=f.copy(); d["target"]=y; d["future_return"]=future; d["label_band"]=dynamic_band
    return d.dropna(subset=FEATURES+["target","future_return","label_band"])

def _binary_reliability(probs, actual, bins=5):
    edges=np.linspace(0.0,1.0,bins+1); rows=[]; ece=0.0
    for i in range(bins):
        mask=(probs>=edges[i]) & ((probs<edges[i+1]) if i<bins-1 else (probs<=edges[i+1]))
        if mask.any():
            conf=float(probs[mask].mean()); observed=float(actual[mask].mean()); count=int(mask.sum())
            ece += count/len(probs)*abs(observed-conf)
            rows.append({"bin":f"{edges[i]:.1f}-{edges[i+1]:.1f}","count":count,
                         "mean_probability_up":conf,"observed_up_rate":observed})
    return float(ece),rows

def train_and_evaluate(df,horizon=15,confidence=.60):
    """Purged chronological fit/calibration/locked-test evaluation.

    Each adjacent partition is separated by at least `horizon` observations so
    labels whose future windows cross a boundary cannot leak across partitions.
    """
    horizon=max(1,int(horizon)); data=build_training_set(df,horizon)
    if len(data)<900 or data.target.nunique()<2: raise ValueError(f"Not enough usable training examples ({len(data)}); 900+ are required for purged calibration.")
    n=len(data); fit_end=int(n*.60); cal_end=int(n*.80)
    fit=data.iloc[:max(0,fit_end-horizon)]
    cal=data.iloc[fit_end:max(fit_end,cal_end-horizon)]
    test=data.iloc[cal_end:]
    if len(fit)<500 or len(cal)<100 or len(test)<100 or any(x.target.nunique()<2 for x in (fit,cal,test)):
        raise ValueError("Insufficient samples/classes after purged chronological fit, calibration and locked-test partitions.")
    base=Pipeline([("scale",StandardScaler()),("logit",LogisticRegression(C=.25,max_iter=1500,class_weight="balanced"))])
    base.fit(fit[FEATURES],fit.target.astype(int))
    # Platt calibration is fit on a later, disjoint block; test remains untouched.
    cal_raw=np.clip(base.predict_proba(cal[FEATURES])[:,1],1e-5,1-1e-5)
    cal_logits=np.log(cal_raw/(1-cal_raw)).reshape(-1,1)
    calibrator=LogisticRegression(C=1e6,max_iter=1200).fit(cal_logits,cal.target.astype(int))
    raw_test=np.clip(base.predict_proba(test[FEATURES])[:,1],1e-5,1-1e-5)
    test_logits=np.log(raw_test/(1-raw_test)).reshape(-1,1)
    probs=calibrator.predict_proba(test_logits)[:,1]
    pred=(probs>=.5).astype(int); actual=test.target.astype(int).to_numpy()
    active=(probs>=confidence)|(probs<=1-confidence)
    ece,reliability=_binary_reliability(probs,actual)
    cur=make_features(df).iloc[[-1]][FEATURES]
    if cur.isna().any(axis=None): raise ValueError("Latest candle lacks complete features.")
    raw_latest=float(np.clip(base.predict_proba(cur)[0,1],1e-5,1-1e-5))
    latest_logit=np.log(raw_latest/(1-raw_latest)).reshape(1,-1)
    p=float(calibrator.predict_proba(latest_logit)[0,1])
    return {"p_up":p,"signal":"UP" if p>=confidence else "DOWN" if p<=1-confidence else "NO TRADE",
      "n_samples":len(data),"train_samples":len(fit),"calibration_samples":len(cal),"test_samples":len(test),
      "holdout_accuracy":accuracy_score(actual,pred),"holdout_balanced_accuracy":balanced_accuracy_score(actual,pred),
      "holdout_up_precision":precision_score(actual,pred,pos_label=1,zero_division=0),
      "holdout_up_recall":recall_score(actual,pred,pos_label=1,zero_division=0),
      "holdout_down_precision":precision_score(actual,pred,pos_label=0,zero_division=0),
      "holdout_down_recall":recall_score(actual,pred,pos_label=0,zero_division=0),
      "holdout_up_samples":int((actual==1).sum()),"holdout_down_samples":int((actual==0).sum()),
      "holdout_brier":brier_score_loss(actual,probs),"holdout_log_loss":log_loss(actual,probs,labels=[0,1]),
      "holdout_ece":ece,"reliability_bins":reliability,"validation_method":"purged chronological 60/20/20 fit-calibration-locked-test",
      "coverage":active.mean(),"selective_accuracy":accuracy_score(actual[active],pred[active]) if active.any() else np.nan,
      "latest_candle":df.iloc[-1].close_time,"latest_price":float(df.iloc[-1].close),
      "rsi":float(df.iloc[-1].rsi),"ema9":float(df.iloc[-1].ema9),"ema21":float(df.iloc[-1].ema21),
      "ema50":float(df.iloc[-1].ema50),"ema200":float(df.iloc[-1].ema200),
      "vwap":float(df.iloc[-1].vwap),"macd":float(df.iloc[-1].macd),
      "macd_signal":float(df.iloc[-1].macd_signal),"macd_hist":float(df.iloc[-1].macd_hist),
      "bb_upper":float(df.iloc[-1].bb_upper),"bb_mid":float(df.iloc[-1].bb_mid),
      "bb_lower":float(df.iloc[-1].bb_lower),"atr":float(df.iloc[-1].atr),
      "adx":float(df.iloc[-1].adx),"stoch_rsi":float(df.iloc[-1].stoch_rsi),
      "obv_slope":float(df.iloc[-1].obv_slope) if pd.notna(df.iloc[-1].obv_slope) else np.nan,
      "volume_ratio":float(df.iloc[-1].vol_ratio) if pd.notna(df.iloc[-1].vol_ratio) else np.nan}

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
    # Binary contract asks are derived from the opposite-side best bid:
    # YES ask = 1 - best NO bid; NO ask = 1 - best YES bid.
    ya=1-nb if np.isfinite(nb) else np.nan
    na=1-yb if np.isfinite(yb) else np.nan
    spread=ya-yb if np.isfinite(ya) and np.isfinite(yb) else np.nan
    ydepth=sum(s for _,s in yes[:5]); ndepth=sum(s for _,s in no[:5])
    imbalance=(ydepth-ndepth)/(ydepth+ndepth) if ydepth+ndepth else np.nan
    mid=(yb+ya)/2 if np.isfinite(yb) and np.isfinite(ya) else yb
    # V7 microstructure diagnostics from displayed depth (not hidden liquidity).
    total=ydepth+ndepth
    weighted_imbalance=imbalance
    if total:
        weighted_imbalance=(sum(sz/(i+1) for i,(_,sz) in enumerate(yes[:5]))-
                            sum(sz/(i+1) for i,(_,sz) in enumerate(no[:5])))/(
                            sum(sz/(i+1) for i,(_,sz) in enumerate(yes[:5]))+
                            sum(sz/(i+1) for i,(_,sz) in enumerate(no[:5])) or np.nan)
    microprice=((ya*ydepth)+(yb*ndepth))/total if total and np.isfinite(ya) and np.isfinite(yb) else np.nan
    top_yes=yes[0][1] if yes else 0.0; top_no=no[0][1] if no else 0.0
    top_imbalance=(top_yes-top_no)/(top_yes+top_no) if top_yes+top_no else np.nan
    return {"yes_bid":yb,"yes_ask":ya,"no_bid":nb,"no_ask":na,"mid":mid,"spread":spread,"yes_depth_5":ydepth,"no_depth_5":ndepth,
            "depth_imbalance":imbalance,"weighted_depth_imbalance":weighted_imbalance,
            "top_level_imbalance":top_imbalance,"microprice":microprice,"yes_levels":yes,"no_levels":no}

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

# --- V4.5 opportunity scanner, fee-aware EV, and settlement journal ---
import sqlite3
from pathlib import Path

DATA_DIR = Path(os.getenv('KALSHI_DATA_DIR', str(Path(__file__).resolve().parent)))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / 'kalshi_eth_history.sqlite3'


def get_all_open_eth_markets(page_size=100, max_pages=10):
    """Fetch all available open ETH 15-minute markets using API pagination."""
    collected, cursor = [], None
    for _ in range(max_pages):
        params = {"series_ticker": "KXETH15M", "status": "open", "limit": page_size}
        if cursor:
            params["cursor"] = cursor
        payload = _kalshi("/markets", params)
        batch = payload.get("markets", []) or []
        collected.extend(batch)
        cursor = payload.get("cursor")
        if not cursor or not batch:
            break
    # Keep newest/active market records unique by ticker.
    unique = {m.get("ticker"): m for m in collected if m.get("ticker")}
    return sorted(unique.values(), key=lambda m: m.get("close_time", "9999"))


def estimate_kalshi_fee(price, contracts=1, taker_rate=0.07, maker_rate=0.0175, liquidity="taker"):
    """Estimate exchange fee in dollars using configurable rate and cent rounding.

    Kalshi fee schedules can vary by market/product and may change. The UI exposes
    the assumed rate; verify the applicable schedule before relying on this estimate.
    Formula used: rate * contracts * price * (1-price), rounded UP to cents per order.
    """
    if not np.isfinite(price) or price <= 0 or price >= 1 or contracts <= 0:
        return 0.0
    rate = maker_rate if str(liquidity).lower() == "maker" else taker_rate
    raw = float(rate) * int(contracts) * float(price) * (1.0 - float(price))
    return float(np.ceil(raw * 100.0 - 1e-10) / 100.0)


def entry_price_intelligence(probability, ask, contracts=1, taker_rate=0.07,
                             maker_rate=0.0175, liquidity="taker",
                             slippage_per_contract=0.0, min_net_ev=0.01):
    """Estimate executable-price economics for a $1 binary contract.

    The maximum entry is the highest whole-cent ask from $0.01 to $0.99
    whose estimated net EV still meets min_net_ev after configured fees and
    slippage. It is a model estimate, not a quote or order instruction.
    """
    if (not np.isfinite(probability) or not np.isfinite(ask) or
            probability < 0 or probability > 1 or ask <= 0 or ask >= 1):
        return {"max_entry_price": np.nan, "net_ev": np.nan,
                "quality": "UNAVAILABLE", "edge_to_max": np.nan}
    ev = fee_adjusted_ev(probability, ask, contracts, taker_rate, maker_rate,
                         liquidity, slippage_per_contract)["net_ev_per_contract"]
    valid_prices = []
    for cents in range(1, 100):
        price = cents / 100.0
        candidate_ev = fee_adjusted_ev(probability, price, contracts, taker_rate,
                                       maker_rate, liquidity, slippage_per_contract)["net_ev_per_contract"]
        if np.isfinite(candidate_ev) and candidate_ev >= min_net_ev:
            valid_prices.append(price)
    max_entry = max(valid_prices) if valid_prices else np.nan
    if not np.isfinite(ev): quality = "UNAVAILABLE"
    elif ev >= 0.05: quality = "STRONG"
    elif ev >= 0.02: quality = "GOOD"
    elif ev > 0: quality = "MARGINAL"
    else: quality = "NEGATIVE"
    return {"max_entry_price": max_entry, "net_ev": ev, "quality": quality,
            "edge_to_max": max_entry - ask if np.isfinite(max_entry) else np.nan}


def fee_adjusted_ev(probability, price, contracts=1, taker_rate=0.07,
                    maker_rate=0.0175, liquidity="taker", slippage_per_contract=0.0):
    """Return per-contract net EV and order-level fee estimate for a $1 binary payout."""
    if not np.isfinite(probability) or not np.isfinite(price):
        return {"fee_total": np.nan, "fee_per_contract": np.nan,
                "net_ev_per_contract": np.nan, "net_ev_total": np.nan}
    fee_total = estimate_kalshi_fee(price, contracts, taker_rate, maker_rate, liquidity)
    fee_per = fee_total / int(contracts)
    net_per = float(probability) - float(price) - fee_per - float(slippage_per_contract)
    return {"fee_total": fee_total, "fee_per_contract": fee_per,
            "net_ev_per_contract": net_per, "net_ev_total": net_per * int(contracts)}


def init_history_db(db_path=DB_PATH):
    conn = sqlite3.connect(str(db_path))
    conn.execute("""CREATE TABLE IF NOT EXISTS market_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT, captured_at TEXT NOT NULL,
        ticker TEXT NOT NULL, close_time TEXT, status TEXT,
        yes_bid REAL, yes_ask REAL, no_ask REAL, spread REAL,
        model_p_yes REAL, model_confidence REAL,
        yes_net_ev REAL, no_net_ev REAL, candidate TEXT,
        yes_depth_5 REAL, no_depth_5 REAL,
        feature_json TEXT, target_price REAL, binance_spot REAL,
        distance_to_target REAL, seconds_to_close REAL, depth_imbalance REAL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS market_outcomes (
        ticker TEXT PRIMARY KEY, title TEXT, close_time TEXT, status TEXT,
        result TEXT, settled_at TEXT, last_checked_at TEXT
    )""")
    existing = {r[1] for r in conn.execute("PRAGMA table_info(market_snapshots)")}
    additions = {"feature_json":"TEXT", "target_price":"REAL", "binance_spot":"REAL",
                 "distance_to_target":"REAL", "seconds_to_close":"REAL", "depth_imbalance":"REAL"}
    for name, typ in additions.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE market_snapshots ADD COLUMN {name} {typ}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_snap_ticker_time ON market_snapshots(ticker,captured_at)")
    conn.commit()
    return conn


def save_market_snapshot(row, db_path=DB_PATH, feature_snapshot=None):
    """Persist quote, contemporaneous Binance features, and contract context."""
    conn = init_history_db(db_path)
    features = feature_snapshot or row.get("feature_snapshot") or {}
    feature_json = json.dumps({k: (None if pd.isna(v) else float(v)) for k, v in features.items()})
    conn.execute("""INSERT INTO market_snapshots
      (captured_at,ticker,close_time,status,yes_bid,yes_ask,no_ask,spread,
       model_p_yes,model_confidence,yes_net_ev,no_net_ev,candidate,yes_depth_5,no_depth_5,
       feature_json,target_price,binance_spot,distance_to_target,seconds_to_close,depth_imbalance)
      VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
      (datetime.now(timezone.utc).isoformat(), row.get("ticker"), row.get("close_time"),
       row.get("status"), row.get("yes_bid"), row.get("yes_ask"), row.get("no_ask"),
       row.get("spread"), row.get("model_p_yes"), row.get("model_confidence"),
       row.get("yes_net_ev"), row.get("no_net_ev"), row.get("candidate"),
       row.get("yes_depth_5"), row.get("no_depth_5"), feature_json,
       row.get("target_price"), row.get("binance_spot"), row.get("distance_to_target"),
       row.get("seconds_to_close"), row.get("depth_imbalance")))
    conn.commit()
    conn.close()


def record_market_outcome(market, db_path=DB_PATH):
    """Persist a result only when the API reports a recognized terminal outcome."""
    ticker = market.get("ticker")
    result = str(market.get("result", "")).lower()
    status = str(market.get("status", "")).lower()
    if not ticker:
        return False
    if result not in {"yes", "no", "void", "scalar"}:
        return False
    now = datetime.now(timezone.utc).isoformat()
    conn = init_history_db(db_path)
    conn.execute("""INSERT INTO market_outcomes
      (ticker,title,close_time,status,result,settled_at,last_checked_at)
      VALUES (?,?,?,?,?,?,?)
      ON CONFLICT(ticker) DO UPDATE SET status=excluded.status,
      result=excluded.result, settled_at=COALESCE(market_outcomes.settled_at,excluded.settled_at),
      last_checked_at=excluded.last_checked_at""",
      (ticker, market.get("title"), market.get("close_time"), status, result,
       now if status in {"settled", "determined"} else None, now))
    conn.commit(); conn.close()
    return True


def refresh_tracked_outcomes(db_path=DB_PATH, max_checks=100):
    """Re-check previously observed tickers; persist official result when available."""
    conn = init_history_db(db_path)
    rows = conn.execute("SELECT ticker FROM market_outcomes ORDER BY last_checked_at LIMIT ?", (max_checks,)).fetchall()
    # Include tickers first seen in snapshots, not just rows already in outcomes.
    snap_rows = conn.execute("""SELECT DISTINCT s.ticker FROM market_snapshots s
        LEFT JOIN market_outcomes o ON o.ticker=s.ticker
        WHERE o.ticker IS NULL ORDER BY s.ticker LIMIT ?""", (max_checks,)).fetchall()
    tickers = list(dict.fromkeys([r[0] for r in rows + snap_rows]))[:max_checks]
    conn.close()
    updated = 0
    for ticker in tickers:
        try:
            market = get_market(ticker)
            if market and record_market_outcome(market, db_path):
                updated += 1
            else:
                # Keep a row so this ticker is revisited on subsequent refreshes.
                conn = init_history_db(db_path)
                conn.execute("""INSERT INTO market_outcomes(ticker,last_checked_at)
                    VALUES(?,?) ON CONFLICT(ticker) DO UPDATE SET last_checked_at=excluded.last_checked_at""",
                    (ticker, datetime.now(timezone.utc).isoformat()))
                conn.commit(); conn.close()
        except Exception:
            continue
    return updated


def get_history_summary(db_path=DB_PATH):
    conn = init_history_db(db_path)
    snapshots = pd.read_sql_query("SELECT COUNT(*) AS n, COUNT(DISTINCT ticker) AS markets, MAX(captured_at) AS last_capture FROM market_snapshots", conn)
    outcomes = pd.read_sql_query("SELECT * FROM market_outcomes WHERE result IN ('yes','no') ORDER BY settled_at DESC", conn)
    conn.close()
    return snapshots.iloc[0].to_dict(), outcomes


# ---------------- Actual Kalshi settlement learning ----------------
SETTLEMENT_FEATURES = FEATURES + ["target_distance_pct", "seconds_to_close", "yes_bid", "yes_ask",
    "no_ask", "spread", "yes_depth_5", "no_depth_5", "depth_imbalance"]
SETTLEMENT_MODEL_PATH = DATA_DIR / 'kalshi_settlement_model.joblib'


def _settlement_row(feature_values, market_row):
    row = {k: feature_values.get(k, np.nan) for k in FEATURES}
    spot, target = market_row.get("binance_spot", np.nan), market_row.get("target_price", np.nan)
    row.update({"target_distance_pct": ((float(target)-float(spot))/float(spot)
                if pd.notna(target) and pd.notna(spot) and float(spot) else np.nan),
        "seconds_to_close":market_row.get("seconds_to_close",np.nan),
        "yes_bid":market_row.get("yes_bid",np.nan), "yes_ask":market_row.get("yes_ask",np.nan),
        "no_ask":market_row.get("no_ask",np.nan), "spread":market_row.get("spread",np.nan),
        "yes_depth_5":market_row.get("yes_depth_5",np.nan),
        "no_depth_5":market_row.get("no_depth_5",np.nan),
        "depth_imbalance":market_row.get("depth_imbalance",np.nan)})
    return pd.DataFrame([[row[k] for k in SETTLEMENT_FEATURES]], columns=SETTLEMENT_FEATURES)


def load_settlement_model():
    if not SETTLEMENT_MODEL_PATH.exists(): return None
    try:
        bundle = joblib.load(SETTLEMENT_MODEL_PATH)
        # Only expose a model that passed the held-out validation gate.
        return bundle if bundle.get("validation_passed") is True else None
    except Exception:
        return None


def settlement_model_probability(bundle, feature_values, market_row):
    if not bundle: return np.nan
    x=_settlement_row(feature_values, market_row)
    raw=float(np.clip(bundle["base_model"].predict_proba(x)[0,1],1e-5,1-1e-5))
    logit=np.log(raw/(1-raw))
    return float(bundle["calibrator"].predict_proba(np.array([[logit]]))[0,1])


def count_labeled_settlement_markets(db_path=DB_PATH):
    conn=init_history_db(db_path)
    row=conn.execute("""SELECT COUNT(DISTINCT s.ticker) FROM market_snapshots s
        JOIN market_outcomes o ON o.ticker=s.ticker
        WHERE o.result IN ('yes','no') AND s.feature_json IS NOT NULL AND s.feature_json<>''""").fetchone()
    conn.close()
    return int(row[0] or 0)


def train_kalshi_settlement_model(db_path=DB_PATH, min_markets=250):
    """Train a calibrated YES settlement model using one latest snapshot per settled ticker."""
    conn=init_history_db(db_path)
    data=pd.read_sql_query("""SELECT s.*,o.result FROM market_snapshots s JOIN market_outcomes o
        ON o.ticker=s.ticker WHERE o.result IN ('yes','no') AND s.feature_json IS NOT NULL
        AND s.feature_json<>'' ORDER BY COALESCE(o.settled_at,s.close_time),s.captured_at""",conn)
    conn.close()
    if data.empty: raise ValueError('No labeled snapshots yet. Keep the bot running until markets settle.')
    data=data.sort_values(['ticker','captured_at']).groupby('ticker',as_index=False).tail(1).copy()
    data['target']=(data.result.str.lower()=='yes').astype(int)
    if len(data)<min_markets or data.target.nunique()<2:
        raise ValueError(f'Need at least {min_markets} settled markets with both YES and NO results; currently {len(data)}.')
    rows=[]
    for _,r in data.iterrows():
        try:
            fv=json.loads(r.feature_json or '{}')
            mr={k:r.get(k,np.nan) for k in ['binance_spot','target_price','seconds_to_close','yes_bid','yes_ask','no_ask','spread','yes_depth_5','no_depth_5','depth_imbalance']}
            vals=_settlement_row(fv,mr).iloc[0].to_dict()
            rows.append({**vals,'target':int(r.target),'sort_time':str(r.close_time or r.captured_at)})
        except Exception: continue
    frame=pd.DataFrame(rows).replace([np.inf,-np.inf],np.nan).sort_values('sort_time').reset_index(drop=True)
    if len(frame)<min_markets or frame.target.nunique()<2: raise ValueError('Too few complete feature snapshots after cleaning.')
    n=len(frame); a=int(n*.65); b=int(n*.80)
    fit,cal,test=frame.iloc[:a],frame.iloc[a:b],frame.iloc[b:]
    if len(fit)<65 or len(cal)<15 or len(test)<20 or fit.target.nunique()<2 or cal.target.nunique()<2 or test.target.nunique()<2:
        raise ValueError('Need at least 250 settled markets with both YES and NO represented across fit, calibration, and test partitions (including at least 20 test markets).')
    # Diverse probability ensemble. All members train on the same chronological fit block.
    # Logistic regression remains a transparent baseline; tree models capture nonlinear interactions.
    ensemble=VotingClassifier(estimators=[
        ('logit',LogisticRegression(C=.35,max_iter=2000,class_weight='balanced')),
        ('rf',RandomForestClassifier(n_estimators=220,min_samples_leaf=5,max_features='sqrt',class_weight='balanced_subsample',random_state=41,n_jobs=-1)),
        ('extra',ExtraTreesClassifier(n_estimators=220,min_samples_leaf=5,max_features='sqrt',class_weight='balanced',random_state=42,n_jobs=-1)),
        ('histgb',HistGradientBoostingClassifier(max_iter=140,learning_rate=.04,max_leaf_nodes=15,l2_regularization=1.0,random_state=43))
    ], voting='soft', weights=[1,1,1,1])
    base=Pipeline([('impute',SimpleImputer(strategy='median', add_indicator=True)),('scale',StandardScaler()),('ensemble',ensemble)])
    base.fit(fit[SETTLEMENT_FEATURES],fit.target.astype(int))
    raw=np.clip(base.predict_proba(cal[SETTLEMENT_FEATURES])[:,1],1e-5,1-1e-5)
    logits=np.log(raw/(1-raw)).reshape(-1,1)
    calibrator=LogisticRegression(C=1e6,max_iter=1000).fit(logits,cal.target.astype(int))
    test_raw=np.clip(base.predict_proba(test[SETTLEMENT_FEATURES])[:,1],1e-5,1-1e-5)
    test_logits=np.log(test_raw/(1-test_raw)).reshape(-1,1)
    probs=calibrator.predict_proba(test_logits)[:,1]
    actual=test.target.astype(int).to_numpy(); pred=(probs>=.5).astype(int)
    test_accuracy=float(accuracy_score(actual,pred))
    test_balanced=float(balanced_accuracy_score(actual,pred))
    test_brier=float(brier_score_loss(actual,probs))
    test_logloss=float(log_loss(actual,probs,labels=[0,1]))
    # Conservative research gate: beat chance on balanced accuracy and the
    # uninformative 50/50 baseline on both proper scoring rules.
    validation_passed = bool(len(test)>=20 and test_balanced>0.50 and test_brier<0.25 and test_logloss<np.log(2))
    bundle={'base_model':base,'calibrator':calibrator,'trained_at':datetime.now(timezone.utc).isoformat(),
        'markets':int(len(frame)),'fit_markets':int(len(fit)),'calibration_markets':int(len(cal)),
        'test_markets':int(len(test)),'test_accuracy':test_accuracy,
        'test_balanced_accuracy':test_balanced,'test_brier':test_brier,
        'test_log_loss':test_logloss,'validation_passed':validation_passed}
    if not validation_passed:
        raise ValueError(f'Model did not pass held-out validation; it remains disabled. Test balanced accuracy={test_balanced:.3f}, Brier={test_brier:.3f} (must be <0.250), log loss={test_logloss:.3f} (must be <0.693). Collect more settled markets and try again.')
    # V8 paired champion/challenger test: score the incumbent on these exact same
    # untouched observations, rather than comparing metrics from different date ranges.
    incumbent = load_settlement_model()
    if incumbent:
        try:
            old_raw=np.clip(incumbent['base_model'].predict_proba(test[SETTLEMENT_FEATURES])[:,1],1e-5,1-1e-5)
            old_logits=np.log(old_raw/(1-old_raw)).reshape(-1,1)
            old_probs=incumbent['calibrator'].predict_proba(old_logits)[:,1]
            old_brier=float(brier_score_loss(actual,old_probs)); old_logloss=float(log_loss(actual,old_probs,labels=[0,1]))
            bundle.update({'paired_incumbent_brier':old_brier,'paired_incumbent_log_loss':old_logloss,
                           'paired_test_markets':int(len(test))})
            if test_brier > old_brier * 1.10 or test_logloss > old_logloss * 1.10:
                raise ValueError(f'Challenger regressed on the same locked test markets; incumbent retained. New Brier={test_brier:.4f} vs incumbent={old_brier:.4f}; new log loss={test_logloss:.4f} vs incumbent={old_logloss:.4f}.')
        except KeyError:
            # Legacy bundle without compatible fields: retain incumbent conservatively.
            raise ValueError('Existing incumbent bundle is not compatible with paired V8 evaluation; incumbent retained for manual review.')
    # Expanding chronological diagnostics (no shuffled CV); informational and
    # deliberately separate from the final locked test block.
    wf=[]
    for frac in (.50,.60,.70):
        end=int(n*frac); nxt=min(n,int(n*(frac+.08)))
        wf_train=frame.iloc[:end]; wf_test=frame.iloc[end:nxt]
        if end>=80 and len(wf_test)>=20 and wf_train.target.nunique()==2 and wf_test.target.nunique()==2:
            wf_model=Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler()),
                               ('logit',LogisticRegression(C=.35,max_iter=1500,class_weight='balanced'))])
            wf_model.fit(wf_train[SETTLEMENT_FEATURES],wf_train.target.astype(int))
            wp=wf_model.predict_proba(wf_test[SETTLEMENT_FEATURES])[:,1]; wy=wf_test.target.astype(int).to_numpy()
            wf.append({'fit_markets':int(end),'validation_markets':int(len(wf_test)),
                       'balanced_accuracy':float(balanced_accuracy_score(wy,(wp>=.5).astype(int))),
                       'brier':float(brier_score_loss(wy,wp)),
                       'log_loss':float(log_loss(wy,wp,labels=[0,1]))})
    bundle.update({'model_family':'Logistic + RandomForest + ExtraTrees + HistGradientBoosting soft-voting ensemble',
                   'walk_forward_diagnostics':wf,'validation_method':'chronological fit/calibration/locked test plus expanding-window logistic baseline diagnostics',
                   'test_class_balance':{'no':int((actual==0).sum()),'yes':int((actual==1).sum())}})
    joblib.dump(bundle,SETTLEMENT_MODEL_PATH)
    return bundle


def scan_market(market, model, confidence_floor=0.55, gross_edge_floor=0.025,
                max_spread=0.12, min_seconds_to_close=60, min_depth=0,
                contracts=1, taker_rate=0.07, maker_rate=0.0175,
                liquidity="taker", slippage=0.0, settlement_probability=None, settlement_model_bundle=None, feature_values=None):
    """Rank only when a Kalshi settlement-trained YES probability is available."""
    ticker = market.get("ticker", "")
    book = get_orderbook(ticker)
    ob = analyze_orderbook(book)
    yb, ya, spread = ob["yes_bid"], ob["yes_ask"], ob["spread"]
    na = ob.get("no_ask", np.nan)
    # Use a separately trained YES-settlement model; never substitute Binance P(UP).
    if settlement_model_bundle is not None and feature_values is not None:
        target_for_model = get_market_target(market)
        model_context = {"binance_spot": float(model["latest_price"]), "target_price": target_for_model,
            "seconds_to_close": seconds_to_close(market), "yes_bid": yb, "yes_ask": ya, "no_ask": na,
            "spread": spread, "yes_depth_5": ob["yes_depth_5"], "no_depth_5": ob["no_depth_5"],
            "depth_imbalance": ob["depth_imbalance"]}
        settlement_probability = settlement_model_probability(settlement_model_bundle, feature_values, model_context)
    py = float(settlement_probability) if settlement_probability is not None and np.isfinite(settlement_probability) else np.nan
    pn = 1.0-py if np.isfinite(py) else np.nan
    confidence = max(py, pn) if np.isfinite(py) else 0.0
    close_sec = seconds_to_close(market)
    yev = fee_adjusted_ev(py, ya, contracts, taker_rate, maker_rate, liquidity, slippage)
    nev = fee_adjusted_ev(pn, na, contracts, taker_rate, maker_rate, liquidity, slippage)
    reasons = []
    if not np.isfinite(py): reasons.append("waiting for Kalshi settlement-trained model")
    if confidence < confidence_floor: reasons.append("confidence below minimum")
    if not np.isfinite(ya) or not np.isfinite(na): reasons.append("incomplete executable quotes")
    if not np.isfinite(spread) or spread > max_spread: reasons.append("spread too wide")
    if close_sec is not None and close_sec < min_seconds_to_close: reasons.append("too close to close")
    if max(ob["yes_depth_5"], ob["no_depth_5"]) < min_depth: reasons.append("insufficient displayed depth")
    best_gross = max(py-ya if np.isfinite(ya) else -np.inf,
                     pn-na if np.isfinite(na) else -np.inf)
    best_net = max(yev["net_ev_per_contract"], nev["net_ev_per_contract"])
    if best_gross < gross_edge_floor: reasons.append("gross edge below minimum")
    candidate = "YES" if yev["net_ev_per_contract"] >= nev["net_ev_per_contract"] else "NO"
    if not np.isfinite(best_net) or best_net <= 0: reasons.append("net EV is not positive after estimated fees")
    if reasons: candidate = "NO TRADE"
    yes_intel = entry_price_intelligence(py, ya, contracts, taker_rate, maker_rate, liquidity, slippage)
    no_intel = entry_price_intelligence(pn, na, contracts, taker_rate, maker_rate, liquidity, slippage)
    return {"ticker":ticker,"title":market.get("title",ticker),"status":market.get("status"),
      "close_time":market.get("close_time"),"seconds_to_close":close_sec,
      "yes_bid":yb,"yes_ask":ya,"no_ask":na,"spread":spread,
      "model_p_yes":py,"model_p_no":pn,"model_confidence":confidence,
      "yes_gross_edge":py-ya if np.isfinite(ya) else np.nan,
      "no_gross_edge":pn-na if np.isfinite(na) else np.nan,
      "yes_fee_total":yev["fee_total"],"no_fee_total":nev["fee_total"],
      "yes_net_ev":yev["net_ev_per_contract"],"no_net_ev":nev["net_ev_per_contract"],
      "yes_max_entry":yes_intel["max_entry_price"],"no_max_entry":no_intel["max_entry_price"],
      "yes_entry_quality":yes_intel["quality"],"no_entry_quality":no_intel["quality"],
      "best_net_ev":best_net,"candidate":candidate,"reasons":"; ".join(reasons),
      "yes_depth_5":ob["yes_depth_5"],"no_depth_5":ob["no_depth_5"],
      "depth_imbalance":ob["depth_imbalance"],"binance_proxy_p_up":float(model["p_up"]),
      "target_price":get_market_target(market),"binance_spot":float(model["latest_price"])}


# ---------------- V5 combined Binance + Kalshi signal layer ----------------
import re

def get_market_target(market):
    """Extract a numeric strike/target only from explicit API fields or clear title text."""
    for key in ("floor_strike", "strike_price", "strike", "cap_strike", "target_price"):
        value = market.get(key)
        try:
            if value is not None and float(value) > 0:
                return float(value)
        except (TypeError, ValueError):
            pass
    text = " ".join(str(market.get(k, "")) for k in ("title", "subtitle", "yes_sub_title", "no_sub_title"))
    patterns = [
        r"(?:above|over|greater than|at least|higher than)\s*\$?\s*([\d,]+(?:\.\d+)?)",
        r"(?:below|under|less than|at most|lower than)\s*\$?\s*([\d,]+(?:\.\d+)?)",
        r"\$\s*([\d,]{3,}(?:\.\d+)?)"
    ]
    for pat in patterns:
        match = re.search(pat, text, re.I)
        if match:
            try:
                value = float(match.group(1).replace(",", ""))
                if value > 100:
                    return value
            except ValueError:
                continue
    return None

def multi_timeframe_summary(candles):
    """Resample completed 1m candles to 3m/5m/15m and summarize EMA/momentum alignment."""
    result = {}
    base = candles.set_index("open_time").sort_index()
    for minutes in (1,3,5,15,60):
        if minutes == 1:
            tf = candles.copy()
        else:
            rule = f"{minutes}min"
            tf = base.resample(rule, label="right", closed="right").agg(
                {"open":"first","high":"max","low":"min","close":"last","volume":"sum"}
            ).dropna().reset_index()
            if len(tf) < 210:
                key = "1h" if minutes == 60 else f"{minutes}m"
                result[key] = {"direction":"INSUFFICIENT DATA","bars":len(tf)}
                continue
            tf["close_time"] = tf.open_time + pd.Timedelta(minutes=minutes)
            tf = add_indicators(tf)
        last = tf.iloc[-1]
        direction = "UP" if last.ema9 > last.ema21 and last.close > last.vwap and last.macd_hist > 0 else (
                    "DOWN" if last.ema9 < last.ema21 and last.close < last.vwap and last.macd_hist < 0 else "NEUTRAL")
        key = "1h" if minutes == 60 else f"{minutes}m"
        result[key] = {"direction":direction,"ema9":float(last.ema9),
            "ema21":float(last.ema21),"ema50":float(last.ema50),"ema200":float(last.ema200),
            "rsi":float(last.rsi),"macd_hist":float(last.macd_hist),"adx":float(last.adx),
            "vwap":float(last.vwap),"bars":len(tf)}
    return result

def build_combined_signal(model, market, orderbook=None, timeframe=None):
    """Rule-transparent direction blend; probabilities remain Binance proxy probabilities."""
    price = float(model["latest_price"])
    target = get_market_target(market)
    distance = (target-price) if target is not None else None
    distance_pct = (distance/price) if target is not None else None
    # Technical votes: directional indicators are transparent, not arbitrary probability boosts.
    votes = {}
    votes["ema_stack"] = 1 if model["ema9"] > model["ema21"] > model["ema50"] else (-1 if model["ema9"] < model["ema21"] < model["ema50"] else 0)
    votes["ema200"] = 1 if price > model["ema200"] else -1
    votes["vwap"] = 1 if price > model["vwap"] else -1
    votes["rsi"] = 1 if model["rsi"] >= 52 else (-1 if model["rsi"] <= 48 else 0)
    votes["macd"] = 1 if model["macd_hist"] > 0 else (-1 if model["macd_hist"] < 0 else 0)
    votes["bollinger"] = 1 if price > model["bb_mid"] else (-1 if price < model["bb_mid"] else 0)
    votes["volume"] = 1 if (model.get("volume_ratio") or 0) >= 1.15 and model["macd_hist"] > 0 else (
                       -1 if (model.get("volume_ratio") or 0) >= 1.15 and model["macd_hist"] < 0 else 0)
    votes["trend_strength"] = 1 if model["adx"] >= 20 and model["ema9"] > model["ema21"] else (
                              -1 if model["adx"] >= 20 and model["ema9"] < model["ema21"] else 0)
    proxy_dir = "UP" if model["p_up"] > .5 else "DOWN" if model["p_up"] < .5 else "NEUTRAL"
    # V7: explicit five-timeframe votes are included in the technical consensus.
    timeframe_votes = {}
    for tf_name in ("1m", "3m", "5m", "15m", "1h"):
        tf_direction = (timeframe or {}).get(tf_name, {}).get("direction", "INSUFFICIENT DATA")
        timeframe_votes[f"tf_{tf_name}"] = 1 if tf_direction == "UP" else -1 if tf_direction == "DOWN" else 0
    votes.update(timeframe_votes)
    vote_score = sum(votes.values())
    technical_dir = "UP" if vote_score >= 3 else "DOWN" if vote_score <= -3 else "NEUTRAL"
    kalshi_metrics = {}
    if orderbook:
        kalshi_metrics = analyze_orderbook(orderbook)
    kalshi_lean = "NEUTRAL"
    if kalshi_metrics and np.isfinite(kalshi_metrics.get("depth_imbalance", np.nan)):
        imbalance = kalshi_metrics["depth_imbalance"]
        kalshi_lean = "UP" if imbalance > .10 else "DOWN" if imbalance < -.10 else "NEUTRAL"
    # Contract direction: the target is displayed and distance is contextual, not treated as a price forecast.
    agreement = (proxy_dir == technical_dir and proxy_dir != "NEUTRAL")
    # Keep the directional call separate from whether conditions justify a trade.
    direction = proxy_dir if agreement else technical_dir if technical_dir != "NEUTRAL" else proxy_dir
    conflict_reasons = []
    if proxy_dir != "NEUTRAL" and technical_dir != "NEUTRAL" and proxy_dir != technical_dir:
        conflict_reasons.append("Binance proxy and technical consensus disagree")
    if kalshi_lean != "NEUTRAL" and direction != kalshi_lean:
        conflict_reasons.append("Kalshi order-book lean opposes the directional call")
    if direction == "NEUTRAL":
        conflict_reasons.append("No directional edge")
    trade_status = "WAIT" if conflict_reasons else "DIRECTION CONFIRMED"
    directional_sources = [x for x in (proxy_dir, technical_dir, kalshi_lean) if x != "NEUTRAL"]
    agreement_count = sum(x == direction for x in directional_sources) if direction != "NEUTRAL" else 0
    agreement_pct = agreement_count / len(directional_sources) if directional_sources else 0.0
    # This is an evidence-agreement statistic, not a probability of winning.
    if trade_status == "WAIT" or agreement_pct < .67:
        agreement_grade = "LOW"
    elif agreement_pct >= .99:
        agreement_grade = "HIGH"
    else:
        agreement_grade = "MODERATE"
    # Historical quality is based on the proxy model's untouched holdout metrics.
    # It is deliberately not relabeled as a trade probability or confidence.
    hist_balanced = float(model.get("holdout_balanced_accuracy", 0.5))
    hist_brier = float(model.get("holdout_brier", 0.25))
    historical_quality = float(np.clip(0.5 + (hist_balanced - 0.5) * 2, 0, 1) *
                               np.clip(1 - hist_brier / 0.5, 0, 1))
    return {"signal":direction,"directional_prediction":direction,"trade_status":trade_status,
        "trade_wait_reasons":conflict_reasons,"signal_agreement_count":agreement_count,
        "signal_agreement_total":len(directional_sources),"signal_agreement_pct":agreement_pct,
        "signal_agreement_grade":agreement_grade,"historical_model_quality":historical_quality,
        "historical_balanced_accuracy":hist_balanced,"historical_brier":hist_brier,
        "binance_proxy_direction":proxy_dir,"technical_direction":technical_dir,
        "kalshi_orderbook_lean":kalshi_lean,"vote_score":vote_score,"votes":votes,
        "target_price":target,"distance_to_target":distance,"distance_pct":distance_pct,
        "timeframes":timeframe or {},"kalshi_metrics":kalshi_metrics,
        "p_up_proxy":float(model["p_up"]),"p_down_proxy":1-float(model["p_up"]),
        "probability_label":"Binance proxy only — not Kalshi settlement-calibrated",
        "agreement":agreement}
