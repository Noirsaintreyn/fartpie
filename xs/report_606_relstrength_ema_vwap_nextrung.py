"""Report 606 (Dec 2 2026, Rey: 'use volume and current ATRP to decide likeliness of the next target, or EMA positioning or VWAP positioning, or compare small to IWM / large to SPY'). DECLARED BEFORE RESULTS.
Prior (592, 593, 599): flip-time ATRP / volume / body / speed move the ladder <1% Brier; drops and volume spikes reach more but pay worse. So the NEW questions here: (a) relative strength vs the index ETF, (b) position vs EMA and rolling VWAP, (c) does any of it re-rank the NEXT rung given a rung already reached.
Books: SMALL = flips517 (1,504 sub-$5 daily flips; PA = PEAK/ATRP = peak in ATRs; target PA>=x), benchmark IWM (yfinance daily). LARGE = b302 (12,360 flips, 54 names, ret), benchmark SPY. Features at the flip-day close (small, flip close = entry; verified px~close) or the session before the entry (large), all point in time:
 R5, R20 = stock return minus index ETF return over 5 / 20 sessions. Mechanism: a leader (idiosyncratic demand, stronger than its tide) gets follow-through; a flip that merely rides the index fades when the index does. DECLARED: higher = better.
 E20, E50 = (close - EMA20 / EMA50)/ATR14. Mechanism: flip from below the averages = reclaim with overhead supply; above = trend already in place. Declared: higher = better (605/604 lean).
 V20 = (close - rolling 20d VWAP)/ATR14. Same mechanism, declared higher = better.
 IDX20 = index ETF 20-session return (tailwind). Declared higher = better.
Reading: top vs bottom tercile (train 2019-21 cuts frozen), date-clustered OLS, eras train | test (2018 + 2022+) | 22-23 | 24-26. Targets: SMALL P(PA>=3), winsorized r, next-rung P(PA>=5 | PA>=3), P(PA>=3 | PA>=2); LARGE ret. 6 features x ~5 targets = about 30 looks, so the bar is ADMIT = test |t|>=2.8 and same sign in train, 22-23, 24-26. Also logistic Brier vs the FLAT pooled ladder (train 2019-21 -> test), with a baseline model on ATRP+VOLR only, then + the six new features.
"""
import sys, os, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
SC = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
import yfinance as yf
def etf(t):
    p = f'/tmp/etf_{t}.pkl'
    if t == 'SPY': q = pd.read_parquet('data/yahoo/daily_v/SPY.parquet'); q.columns = [c.lower() for c in q.columns]; q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) is not None else pd.to_datetime(q.index); return q.sort_index()
    d = yf.download(t, start='2017-06-01', progress=False, auto_adjust=False); d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); return d
def feats(q, ix):
    q = q[['high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]; C = q.close; tp = (q.high + q.low + C) / 3; v = q.volume.astype(float)
    pc = C.shift(1); atr = pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    i = ix.close.reindex(q.index).ffill(); o = pd.DataFrame(index=q.index)
    o['R5'] = C.pct_change(5) - i.pct_change(5); o['R20'] = C.pct_change(20) - i.pct_change(20)
    o['E20'] = (C - C.ewm(span=20, adjust=False).mean()) / atr; o['E50'] = (C - C.ewm(span=50, adjust=False).mean()) / atr
    vw = (tp * v).rolling(20).sum() / v.rolling(20).sum(); o['V20'] = (C - vw) / atr; o['IDX20'] = i.pct_change(20); o['_c'] = C; return o
FE = ['R5', 'R20', 'E20', 'E50', 'V20', 'IDX20']
def attach(D, bars, ix, same_day):
    cache = {}; res = []; chk = []
    for t, d in zip(D.tk, D.day):
        if t not in cache:
            q = bars(t); cache[t] = feats(q, ix) if q is not None and len(q) > 120 else None
        f = cache[t]
        if f is None: res.append([np.nan] * len(FE)); continue
        j = f.index.searchsorted(pd.Timestamp(d), side='right' if same_day else 'left') - 1
        res.append(list(f.iloc[j][FE]) if j >= 0 else [np.nan] * len(FE))
    return pd.concat([D.reset_index(drop=True), pd.DataFrame(res, columns=FE)], axis=1)
def tert(D, c, y, tag, sub=None):
    S = D if sub is None else D[sub]; tr = S.era == '2019-21'; v = S[c]; lo, hi = v[tr].quantile([1 / 3, 2 / 3]); out = f'   {tag:<6}'; rr = {}
    for per, sel in (('train', tr), ('test', ~tr), ('22-23', S.era == '2022-23'), ('24-26', S.era == '2024-26')):
        g = S[sel & ((v <= lo) | (v >= hi)) & v.notna() & S[y].notna()]; on = g[c] >= hi
        if len(g) < 40 or on.sum() < 12 or (~on).sum() < 12: out += f'| {per}: n/a '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: n{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f} '
    print(out); te = rr.get('test')
    if te and abs(te[1]) >= 2.8 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '22-23', '24-26')): print(f'   >> ADMIT {tag} on {y}: test t {te[1]:+.1f}')
# ---------- SMALL
F = pickle.load(open(SC + 'ext/flips517.pkl', 'rb')); F = F.rename(columns={'d': 'day'}); F['day'] = pd.to_datetime(F.day).dt.normalize(); F['PA'] = F.PEAK / F.ATRP; F['rw'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95))
W = pickle.load(open(SC + 'ext/wide_daily_ohlcv.pkl', 'rb')); IWM = etf('IWM'); D = attach(F, lambda t: W.get(t), IWM, True); D['era'] = R.eraof(D.day)
# verify px ~ close on flip day
chk = []
for t, d, px in zip(F.tk[:300], F.day[:300], F.px[:300]):
    q = W.get(t)
    if q is not None and pd.Timestamp(d) in q.index: chk.append(abs(q.close.loc[pd.Timestamp(d)] / px - 1) < .03)
print(f'SMALL flips {len(D)}; px matches flip-day close in {np.mean(chk):.0%} of 300 checked; coverage ' + ' '.join(f'{c} {D[c].notna().mean():.0%}' for c in FE))
D['P3'] = (D.PA >= 3).astype(float); D['n53'] = np.where(D.PA >= 3, (D.PA >= 5).astype(float), np.nan); D['n32'] = np.where(D.PA >= 2, (D.PA >= 3).astype(float), np.nan); D['n21'] = np.where(D.PA >= 1, (D.PA >= 2).astype(float), np.nan)
for y, lab in (('P3', 'P(PA>=3)'), ('rw', 'winsorized r'), ('n21', 'P(>=2 | reached 1)'), ('n32', 'P(>=3 | reached 2)'), ('n53', 'P(>=5 | reached 3)')):
    print(f'  -- SMALL target {lab}, top minus bottom third (pp); eras train | test | 22-23 | 24-26')
    for c in FE: tert(D, c, y, c)
# Brier vs flat ladder
from sklearn.linear_model import LogisticRegression
RUNG = [1, 2, 3, 5, 8]; tr = D.era == '2019-21'; te = ~tr
def brier(cols, tag):
    X = D[cols].copy(); ok = X.notna().all(axis=1) & D.PA.notna(); mu, sd = X[tr & ok].mean(), X[tr & ok].std().replace(0, 1); Z = ((X - mu) / sd).fillna(0)
    tot = {}; flat = {}
    for x in RUNG:
        y = (D.PA >= x).astype(int); pr = y[tr & ok].mean(); m = LogisticRegression(C=0.3, max_iter=500).fit(Z[tr & ok], y[tr & ok]); p = m.predict_proba(Z[te & ok])[:, 1]
        tot[x] = ((p - y[te & ok]) ** 2).sum(); flat[x] = ((pr - y[te & ok]) ** 2).sum()
    print(f'  {tag:<34} test Brier sum vs FLAT: ' + ' '.join(f'{x}:{(tot[x]/flat[x]-1)*100:+.1f}%' for x in RUNG) + f'  ALL {(sum(tot.values())/sum(flat.values())-1)*100:+.2f}%  (n test {int((te & ok).sum())})')
D['LATRP'] = np.log(D.ATRP); D['LVOLR'] = np.log(D.get('VOLR', pd.Series(1.0, index=D.index)).clip(lower=.1)) if 'VOLR' in D else 0.0
try:
    ft = pd.read_pickle(SC + 'feat596.pkl'); ft['day'] = pd.to_datetime(ft.d).dt.normalize() if 'd' in ft else ft.day; D = D.merge(ft[['tk', 'day', 'VOLR']].drop_duplicates(['tk', 'day']), on=['tk', 'day'], how='left'); D['LVOLR'] = np.log(D.VOLR.clip(lower=.1))
except Exception as e: print('feat596 merge issue', e); D['LVOLR'] = 0.0
print('\n  LOGISTIC Brier vs FLAT pooled ladder (fit 2019-21, scored on 2018 + 2022+; negative = better):')
brier(['LATRP', 'LVOLR'], 'ATRP + VOLR (592-type baseline)'); brier(FE, '6 new (RS, EMA, VWAP, IDX)'); brier(['LATRP', 'LVOLR'] + FE, 'baseline + 6 new'); brier(['R5', 'R20'], 'relative strength vs IWM only'); brier(['E20', 'E50', 'V20'], 'EMA + VWAP position only')
# ---------- LARGE
SPYd = etf('SPY'); B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B = B[['tk', 'day', 'y']]
L = attach(B, R.daily_large, SPYd, False); L['era'] = R.eraof(L.day); L['up'] = (L.y > 0).astype(float)
print(f'\nLARGE flips {len(L)}; coverage ' + ' '.join(f'{c} {L[c].notna().mean():.0%}' for c in FE))
for y, lab in (('y', 'return per flip'), ('up', 'share positive')):
    print(f'  -- LARGE target {lab}, top minus bottom third (pp)')
    for c in FE: tert(L, c, y, c)
