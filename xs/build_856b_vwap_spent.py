"""856b: VWAP distances (session, weekly, anchored at the next-tf / daily regime start) and SPENT_NX (travel since the next-tf flip / its forecast run) (IDEOLOGY 856b)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs')
import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
KEEP = set(map(tuple, pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't']].astype({'t': 'datetime64[ns]'}).values.tolist()))
FC = {}
for book, tf in (('lc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']); L = L[(L.side == 1) & L.P.notna()]
    for r in L[['tk', 't', 'P']].itertuples(): FC[(book, tf, r.tk, pd.Timestamp(r.t))] = np.expm1(r.P)
NXBOOK = {('lc', '15m'): ('lc', '1h'), ('sc', '1h'): ('sc', '4h')}
LEN = {'15m': pd.Timedelta('15min'), '1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h'), 'D': pd.Timedelta('16h')}
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
def sm(q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); return np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
def ends(q, tf):
    st = q.index
    if tf == 'D': return (st.normalize() + pd.Timedelta('16h')).values
    return np.minimum((st + LEN[tf]).values, (st.normalize() + pd.Timedelta('16h')).values)
def regime_start(rr):                       # index where the current regime began, for every bar
    ch = np.r_[True, rr[1:] != rr[:-1]]; idx = np.where(ch, np.arange(len(rr)), 0); return np.maximum.accumulate(idx)
ROWS = []
def run(book, tf, tk, q, htf, z):
    reg, lv, atr = sm(q); h, l, c, v = (q[k].values.astype(float) for k in ('high', 'low', 'close', 'volume')); e = ends(q, tf)
    tp = (h + l + c) / 3; cpv = np.r_[0, np.cumsum(tp * v)]; cv = np.r_[0, np.cumsum(v)]
    vw = lambda s, i: (cpv[i + 1] - cpv[s]) / (cv[i + 1] - cv[s]) if cv[i + 1] > cv[s] else np.nan
    day = q.index.normalize().values; wk = (q.index - pd.to_timedelta(q.index.dayofweek, 'D')).normalize().values
    zd = z.index.normalize().values; zh, zl, zc = (z[k].values.astype(float) for k in ('high', 'low', 'close'))
    trr = np.maximum(zh - zl, np.maximum(abs(zh - np.r_[np.nan, zc[:-1]]), abs(zl - np.r_[np.nan, zc[:-1]]))); atrd = pd.Series(trr).rolling(14).mean().values
    Hp = {}
    for nm, (qq, ttf) in htf.items():
        if qq is None or len(qq) < 60: continue
        rr, ll, aa = sm(qq); Hp[nm] = (rr, aa, ends(qq, ttf), regime_start(rr), qq.index, qq.close.values.astype(float), ttf)
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        t = q.index[i]
        if (book, tf, tk, t) not in KEEP: continue
        row = dict(book=book, tf=tf, tk=tk, t=t); dj = np.searchsorted(zd, day[i], 'left') - 1; A = atrd[dj] if dj >= 14 else np.nan
        s = np.searchsorted(day, day[i], 'left'); row['VW_S'] = (c[i] - vw(s, i)) / atr[i] if atr[i] > 0 else np.nan
        s = np.searchsorted(wk, wk[i], 'left'); row['VW_W'] = (c[i] - vw(s, i)) / A if A > 0 else np.nan
        for nm, (rr, aa, ee, rs, qi, cc, ttf) in Hp.items():
            k = np.searchsorted(ee, e[i], 'right') - 1
            if k < 1: continue
            anchor = qi[rs[k]]; s = np.searchsorted(q.index.values, np.datetime64(anchor), 'left')
            den = aa[k] if nm == 'NX' else A
            if s <= i and den > 0: row['AV_' + nm] = (c[i] - vw(s, i)) / den
            if nm == 'NX' and (book, tf) in NXBOOK:
                if rr[k] == 1:
                    f = FC.get((*NXBOOK[(book, tf)], tk, pd.Timestamp(qi[rs[k]])))
                    row['SPENT_NX'] = (c[i] / cc[rs[k]] - 1) / f if f and f > 0 else np.nan
                else: row['SPENT_NX'] = 0.0
        ROWS.append(row)
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; z = dn(D6[tk])
    q15, q1, q4 = EM.resample(b, '15m', 'pre'), EM.resample(b, '1h', 'pre'), EM.resample(b, '4h', 'rth')
    run('lc', '15m', tk, q15, {'NX': (q1, '1h'), 'D': (z, 'D')}, z); run('lc', '1h', tk, q1, {'NX': (q4, '4h'), 'D': (z, 'D')}, z)
Hh = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in Hh.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; z = dn(ALL[tk])
    q1, q4 = EM.resample(b, '1h', 'rth'), EM.resample(b, '4h', 'rth')
    run('sc', '1h', tk, q1, {'NX': (q4, '4h'), 'D': (z, 'D')}, z); run('sc', '4h', tk, q4, {'NX': (z, 'D'), 'D': (z, 'D')}, z)
V = pd.DataFrame(ROWS); V.to_pickle('/home/claude/data833/r856b_vwap.pkl'); print(V.groupby(['book', 'tf']).size()); print(V.groupby(['book', 'tf'])[['VW_S', 'VW_W', 'AV_NX', 'AV_D', 'SPENT_NX']].describe().T.round(2).to_string())
