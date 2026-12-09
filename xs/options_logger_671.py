"""Forward options logger (report 671). Run once per trading day after the close.

Why: the option ideas in Rey's notes (option/stock volume ratio, call-put IV spread, implied vol vs the HAR forecast,
dealer gamma, opening flow via change in open interest) cannot be backtested here: no option history. This builds it.

What it logs, per name per day (data/options_log/summary.csv, one row each), from Yahoo option chains, expiries <= 90 days:
  S, stock $ volume (20d median), ATRP, HAR daily vol forecast (frozen 669 coefficients),
  call / put volume and open interest (sum over expiries), O/S = option contracts / (stock shares / 100),
  ATM call IV and ATM put IV (expiry nearest 30 days, IV solved from bid/ask mid, Black-Scholes, r = 4%),
  CPIV = OI-weighted call minus put IV over matched strikes (Cremers-Weinbaum), SKEW = OTM put IV (K/S .80-.95) minus ATM call IV (Xing-Zhang-Zhao),
  IV_HAR = ATM IV / (HAR forecast annualised), GEX = sum OI x gamma x 100 x S^2 x 1% (calls +, puts -) and GEXN = GEX / $ volume.
Raw contracts within +-40% of spot are saved per day (data/options_log/raw/YYYY-MM-DD.csv.gz) so the measures can be recomputed and
change-in-OI (opening flow proxy) built later. Yahoo open interest is as of the prior session.

Universe: the frozen 669 panel names with ATR14/close >= 5% and 20d median $vol >= $500k today (wider than the 6.65% HV gate so names
entering the gate already have history), plus SPY / QQQ / IWM. Usage: python3 xs/options_logger_671.py [--max N] [--out DIR]
"""
import argparse, datetime as dt, json, math, os, time, warnings
import numpy as np, pandas as pd, yfinance as yf
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings('ignore')
ap = argparse.ArgumentParser(); ap.add_argument('--max', type=int, default=150); ap.add_argument('--threads', type=int, default=2); ap.add_argument('--pause', type=float, default=0.6); ap.add_argument('--out', default='data/options_log'); ap.add_argument('--names', default='')
A = ap.parse_args(); R_ = 0.04
FZ = json.load(open(os.path.join(os.path.dirname(__file__), 'HOLDOUT_669_frozen.json'))); HC = FZ['har_coef']

def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def bs(S, K, T, s, call):
    if s <= 0 or T <= 0: return max(0.0, (S - K) if call else (K - S))
    d1 = (math.log(S / K) + (R_ + s * s / 2) * T) / (s * math.sqrt(T)); d2 = d1 - s * math.sqrt(T)
    return S * ncdf(d1) - K * math.exp(-R_ * T) * ncdf(d2) if call else K * math.exp(-R_ * T) * ncdf(-d2) - S * ncdf(-d1)
def iv(px, S, K, T, call):
    lo, hi = 1e-3, 8.0
    if not (px > 0) or px < bs(S, K, T, lo, call) or px > bs(S, K, T, hi, call): return np.nan
    for _ in range(60):
        m = (lo + hi) / 2
        if bs(S, K, T, m, call) > px: hi = m
        else: lo = m
    return (lo + hi) / 2
def gamma(S, K, T, s):
    if not (s > 0) or T <= 0: return 0.0
    d1 = (math.log(S / K) + (R_ + s * s / 2) * T) / (s * math.sqrt(T)); return math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi) / (S * s * math.sqrt(T))

today = dt.date.today()
names = A.names.split(',') if A.names else FZ['panel_names']
px = yf.download(sorted(set(names) | {'SPY', 'QQQ', 'IWM'}), period='4mo', auto_adjust=True, progress=False, group_by='ticker', threads=True)
info = {}
for t in sorted(set(names) | {'SPY', 'QQQ', 'IWM'}):
    try: q = px[t].dropna(subset=['Close'])
    except Exception: continue
    if len(q) < 30: continue
    tr = np.maximum(q.High - q.Low, np.maximum((q.High - q.Close.shift()).abs(), (q.Low - q.Close.shift()).abs()))
    atrp = (tr.ewm(alpha=1 / 14, adjust=False).mean() / q.Close).iloc[-1]; dv = (q.Close * q.Volume).rolling(20).median().iloc[-1]
    gkv = (0.5 * np.log(q.High / q.Low) ** 2 - (2 * np.log(2) - 1) * np.log(q.Close / q.Open) ** 2).clip(lower=1e-8)
    harf = math.exp(HC['const'] + HC['d1'] * math.log(math.sqrt(gkv.iloc[-1])) + HC['w5'] * math.log(math.sqrt(gkv.iloc[-5:].mean())) + HC['m22'] * math.log(math.sqrt(gkv.iloc[-22:].mean())))
    info[t] = dict(S=float(q.Close.iloc[-1]), shares_vol=float(q.Volume.iloc[-1]), dv20=float(dv), atrp=float(atrp), harf=harf, last=q.index[-1].date().isoformat())
uni = [t for t, v in info.items() if (v['atrp'] >= 0.05 and v['dv20'] >= 5e5) or t in ('SPY', 'QQQ', 'IWM')]
uni = [t for t in ('SPY', 'QQQ', 'IWM') if t in info] + sorted([t for t in uni if t not in ('SPY', 'QQQ', 'IWM')], key=lambda t: -info[t]['atrp'])[:A.max]
print(f'{today} universe {len(uni)} names (SPY/QQQ/IWM + highest-ATRP names with ATRP>=5%, $vol>=500k)', flush=True)

def one(t):
    try: return one_(t)
    except Exception as e: print('skip', t, str(e)[:80], flush=True); return t, None, []
def one_(t):
    v = info[t]; S = v['S']; out = []
    try:
        T_ = yf.Ticker(t); exps = [e for e in T_.options if 0 < (dt.date.fromisoformat(e) - today).days <= 90]
    except Exception: return t, None, []
    for e in exps:
        ch = None
        for k in range(4):
            try: time.sleep(A.pause); ch = T_.option_chain(e); break
            except Exception as ex_: time.sleep((20 if '429' in str(ex_) or 'Rate' in str(ex_) else 1) * (k + 1))
        if ch is None: continue
        dte = (dt.date.fromisoformat(e) - today).days
        for typ, df in (('C', ch.calls), ('P', ch.puts)):
            d = df[['strike', 'bid', 'ask', 'lastPrice', 'volume', 'openInterest', 'impliedVolatility']].copy(); d['type'] = typ; d['exp'] = e; d['dte'] = dte; out.append(d)
    if not out: return t, None, []
    C = pd.concat(out, ignore_index=True).fillna({'volume': 0, 'openInterest': 0}); C = C[(C.strike / S).between(0.6, 1.4)]
    if C.empty: return t, None, []
    C['T'] = C.dte.clip(lower=1) / 365; C['mid'] = np.where((C.bid > 0) & (C.ask > 0), (C.bid + C.ask) / 2, np.nan)
    C['iv'] = [iv(m, S, K, T, ty == 'C') if m == m else np.nan for m, K, T, ty in zip(C.mid, C.strike, C['T'], C.type)]
    C['ivg'] = C.iv.fillna(C.impliedVolatility.where(C.impliedVolatility > 0.01))
    C['gam'] = [gamma(S, K, T, s) for K, T, s in zip(C.strike, C['T'], C.ivg)]
    gex = float((C.openInterest * C.gam * 100 * S * S * 0.01 * np.where(C.type == 'C', 1, -1)).sum())
    e30 = min(C.exp.unique(), key=lambda e: abs((dt.date.fromisoformat(e) - today).days - 30)); X = C[C.exp == e30]
    def atm(ty):
        z = X[(X.type == ty) & X.iv.notna()]
        return float(z.iloc[(z.strike - S).abs().argsort()[:2]].iv.mean()) if len(z) else np.nan
    civ, piv = atm('C'), atm('P')
    m = X[X.type == 'C'][['strike', 'iv', 'openInterest']].merge(X[X.type == 'P'][['strike', 'iv', 'openInterest']], on='strike', suffixes=('c', 'p')).dropna(subset=['ivc', 'ivp'])
    w = (m.openInterestc + m.openInterestp).values; cpiv = float(np.average(m.ivc - m.ivp, weights=w)) if len(m) and w.sum() > 0 else (float((m.ivc - m.ivp).mean()) if len(m) else np.nan)
    otm = X[(X.type == 'P') & (X.strike / S).between(0.80, 0.95) & X.iv.notna()]; skew = float(otm.iloc[(otm.strike / S - 0.95).abs().argsort()[:1]].iv.mean() - civ) if len(otm) else np.nan
    cv, pv = float(C[C.type == 'C'].volume.sum()), float(C[C.type == 'P'].volume.sum())
    row = dict(date=v['last'], logged=today.isoformat(), tk=t, S=S, atrp=v['atrp'], dv20=v['dv20'], harf=v['harf'], exp30=e30, call_iv=civ, put_iv=piv, CPIV=cpiv, SKEW=skew,
               IV_HAR=(np.nanmean([civ, piv]) / (v['harf'] * math.sqrt(252))) if v['harf'] > 0 else np.nan, call_vol=cv, put_vol=pv,
               call_oi=float(C[C.type == 'C'].openInterest.sum()), put_oi=float(C[C.type == 'P'].openInterest.sum()),
               OS=(cv + pv) / (v['shares_vol'] / 100) if v['shares_vol'] > 0 else np.nan, GEX=gex, GEXN=gex / v['dv20'] if v['dv20'] > 0 else np.nan, n_contracts=len(C))
    C.insert(0, 'tk', t); return t, row, [C.drop(columns=['T'])]

rows, raw = [], []
with ThreadPoolExecutor(A.threads) as ex:
    for t, row, C in ex.map(one, uni):
        if row: rows.append(row); raw += C
os.makedirs(os.path.join(A.out, 'raw'), exist_ok=True)
S_ = pd.DataFrame(rows); f = os.path.join(A.out, 'summary.csv')
if os.path.exists(f):
    old = pd.read_csv(f); S_ = pd.concat([old[~((old.date == S_.date.iloc[0]) & old.tk.isin(S_.tk))], S_]) if len(S_) else old
S_.to_csv(f, index=False, float_format='%.6g')
if raw: pd.concat(raw).to_csv(os.path.join(A.out, 'raw', f'{rows[0]["date"]}.csv.gz'), index=False, float_format='%.6g', compression='gzip')
print(f'logged {len(rows)} names with options (of {len(uni)}); summary rows total {len(S_)}; raw contracts {sum(len(c) for c in raw)}')
