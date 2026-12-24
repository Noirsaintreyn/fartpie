"""856: room-to-travel inputs at each flip (IDEOLOGY 856). Same flips / bars as 853."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs')
import expmove as EM
from vector_core import BREAK_ATR
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
KEEP = set(map(tuple, pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't']].astype({'t': 'datetime64[ns]'}).values.tolist()))
LEN = {'15m': pd.Timedelta('15min'), '1h': pd.Timedelta('1h'), '4h': pd.Timedelta('4h'), 'D': pd.Timedelta('16h')}
NV = {('lc', '15m'): 96, ('lc', '1h'): 26, ('sc', '1h'): 14, ('sc', '4h'): 10}
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
def sm(q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); return np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
def ends(q, tf):
    st = q.index
    if tf == 'D': return (st.normalize() + pd.Timedelta('16h')).values
    return np.minimum((st + LEN[tf]).values, (st.normalize() + pd.Timedelta('16h')).values)
def profile(lo, hi, v, bins=40):
    a, b = np.nanmin(lo), np.nanmax(hi)
    if not b > a: return None
    edges = np.linspace(a, b, bins + 1); prof = np.zeros(bins)
    i0 = np.clip(np.searchsorted(edges, lo) - 1, 0, bins - 1); i1 = np.clip(np.searchsorted(edges, hi) - 1, 0, bins - 1)
    for x0, x1, vv in zip(i0, i1, v): prof[x0:x1 + 1] += vv / (x1 - x0 + 1)
    return edges, prof
def va_of(edges, prof):
    bins = len(prof); p = int(prof.argmax()); tot = prof.sum(); lo_i = hi_i = p; acc = prof[p]
    while acc < .7 * tot and (lo_i > 0 or hi_i < bins - 1):
        up = prof[hi_i + 1] if hi_i < bins - 1 else -1; dw = prof[lo_i - 1] if lo_i > 0 else -1
        if up >= dw: hi_i += 1; acc += up
        else: lo_i -= 1; acc += dw
    return (edges[p] + edges[p + 1]) / 2, edges[hi_i + 1]
def htf_pack(qq, ttf):
    rr, ll, aa = sm(qq); ee = ends(qq, ttf); st = np.where((rr == 1) & (np.r_[0, rr[:-1]] != 1))[0]; return rr, ll, aa, ee, st, qq.close.values.astype(float)
ROWS = []
def run(book, tf, tk, q, htf, z):
    if not any((book, tf, tk) == k[:3] for k in [(book, tf, tk)]): pass
    reg, lv, atr = sm(q); h, l, c, v = (q[k].values.astype(float) for k in ('high', 'low', 'close', 'volume')); e = ends(q, tf); nv = NV[(book, tf)]; o = q.open.values.astype(float)
    Hp = {nm: htf_pack(qq, ttf) for nm, (qq, ttf) in htf.items() if qq is not None and len(qq) >= 60}
    zd = z.index.normalize().values; zh, zl, zc, zv = (z[k].values.astype(float) for k in ('high', 'low', 'close', 'volume'))
    tr = np.maximum(zh - zl, np.maximum(abs(zh - np.r_[np.nan, zc[:-1]]), abs(zl - np.r_[np.nan, zc[:-1]]))); atrd = pd.Series(tr).rolling(14).mean().values
    day = q.index.normalize().values; cache = {}
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        t = q.index[i]
        if (book, tf, tk, t) not in KEEP or i < nv + 2: continue
        row = dict(book=book, tf=tf, tk=tk, t=t)
        for nm, (rr, ll, aa, ee, st, cc) in Hp.items():
            k = np.searchsorted(ee, e[i], 'right') - 1
            if k < 1 or not aa[k] > 0: continue
            row[nm + '_POS'] = (c[i] - ll[k]) / aa[k]
            if rr[k] == 1:
                m = st[np.searchsorted(st, k, 'right') - 1] if (st <= k).any() else None
                row[nm + '_CONS'] = (c[i] - cc[m]) / aa[k] if m is not None else np.nan; row[nm + '_AGE'] = k - m if m is not None else np.nan
            else: row[nm + '_CONS'] = 0.0; row[nm + '_AGE'] = 0.0
        dj = np.searchsorted(zd, day[i], 'left') - 1                       # last completed session before the flip day
        if dj >= 60 and atrd[dj] > 0:
            if dj not in cache:
                pr = profile(zl[dj - 59:dj + 1], zh[dj - 59:dj + 1], zv[dj - 59:dj + 1]); cache[dj] = (pr, va_of(*pr) if pr else None, zh[dj - 59:dj + 1].max())
            pr, va, hi60 = cache[dj]; A = atrd[dj]
            if pr:
                edges, prof = pr; mid = (edges[:-1] + edges[1:]) / 2; tot = prof.sum()
                row['OVH'] = prof[mid > c[i]].sum() / tot
                w = (mid > c[i]) & (mid <= c[i] + A); width = edges[1] - edges[0]
                row['THIN'] = (prof[w].sum() / tot) / max(min(A, edges[-1] - c[i]) / (edges[-1] - edges[0]), width / (edges[-1] - edges[0])) if c[i] < edges[-1] else 0.0
                row['POC_D'] = (va[0] - c[i]) / A; row['VAH_D'] = (va[1] - c[i]) / A
            row['HI_D'] = (hi60 - c[i]) / A
            s = np.searchsorted(day, day[i], 'left'); row['DAYUSED'] = (h[s:i + 1].max() - l[s:i + 1].min()) / A; row['DAYOPEN'] = (c[i] - o[s]) / A
        pi = profile(l[i - nv:i], h[i - nv:i], v[i - nv:i])
        if pi and atr[i] > 0: row['VA_EXT'] = (c[i] - va_of(*pi)[1]) / atr[i]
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
R = pd.DataFrame(ROWS); R.to_pickle('/home/claude/data833/r856_room.pkl'); print(R.groupby(['book', 'tf']).size()); print(R.describe().T.round(3))
