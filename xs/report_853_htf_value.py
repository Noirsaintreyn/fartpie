"""853: higher-timeframe regime, force vs natural flips, value migration and cascades (IDEOLOGY 853)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs')
import expmove as EM
from vector_core import BREAK_ATR
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
C2 = pd.read_pickle('/home/claude/data833/r842.pkl').set_index(['book', 'tf', 'tk', 't'])['C2 +0.5 ATR'].to_dict()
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
def vap(lo, hi, v, bins=40):
    a, b = np.nanmin(lo), np.nanmax(hi)
    if not b > a: return None
    edges = np.linspace(a, b, bins + 1); prof = np.zeros(bins)
    for l_, h_, v_ in zip(lo, hi, v):
        i0, i1 = np.clip(np.searchsorted(edges, [l_, h_]) - 1, 0, bins - 1); prof[i0:i1 + 1] += v_ / (i1 - i0 + 1)
    p = int(prof.argmax()); tot = prof.sum(); lo_i = hi_i = p; acc = prof[p]
    while acc < .7 * tot and (lo_i > 0 or hi_i < bins - 1):
        up = prof[hi_i + 1] if hi_i < bins - 1 else -1; dw = prof[lo_i - 1] if lo_i > 0 else -1
        if up >= dw: hi_i += 1; acc += up
        else: lo_i -= 1; acc += dw
    mid = (edges[:-1] + edges[1:]) / 2; return mid[p], edges[hi_i + 1], edges[lo_i]           # POC, VAH, VAL
ROWS = []
def run(book, tf, tk, q, htf_bars, z):
    reg, lv, atr = sm(q); o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); e = ends(q, tf); nv = NV[(book, tf)]
    H = {}
    for name, (qq, ttf) in htf_bars.items():
        if qq is None or len(qq) < 60: continue
        rr, ll, aa = sm(qq); H[name] = (rr, ll, aa, ends(qq, ttf))
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        p = PRED.get((book, tf, tk, q.index[i]))
        if p is None or i < nv + 2: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; row = dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p, fc=np.expm1(p), run=h[i + 1:j + 1].max() / c[i] - 1, FLIP=c[j] / c[i] - 1, C2=C2.get((book, tf, tk, q.index[i]), np.nan))
        for name, (rr, ll, aa, ee) in H.items():
            k = np.searchsorted(ee, e[i], 'right') - 1
            if k < 1: row[name] = None; continue
            if rr[k] == 1: cls = 'ALIGNED'
            else: d = (ll[k] + BREAK_ATR * aa[k] - c[i]) / aa[k]; cls = 'NEAR' if d <= .5 else 'FAR'
            kj = np.searchsorted(ee, e[j], 'right') - 1; casc = rr[k] == 1 or bool((rr[k + 1:kj + 1] == 1).any()) if kj > k else rr[k] == 1
            row[name] = cls; row[name + '_casc'] = bool(casc)
        va = vap(l[i - nv:i], h[i - nv:i], v[i - nv:i]); lg = vap(l[i + 1:j + 1], h[i + 1:j + 1], v[i + 1:j + 1]) if j > i + 1 else None
        if va: row['FORCE'] = bool(c[i] > va[1]); row['MIGR'] = bool(lg is not None and lg[0] > va[1])
        ROWS.append(row)
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; z = dn(D6[tk])
    q15, q1, q4 = EM.resample(b, '15m', 'pre'), EM.resample(b, '1h', 'pre'), EM.resample(b, '4h', 'rth')
    run('lc', '15m', tk, q15, {'NEXT': (q1, '1h'), 'DAILY': (z, 'D')}, z); run('lc', '1h', tk, q1, {'NEXT': (q4, '4h'), 'DAILY': (z, 'D')}, z)
Hh = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in Hh.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; z = dn(ALL[tk])
    q1, q4 = EM.resample(b, '1h', 'rth'), EM.resample(b, '4h', 'rth')
    run('sc', '1h', tk, q1, {'NEXT': (q4, '4h'), 'DAILY': (z, 'D')}, z); run('sc', '4h', tk, q4, {'NEXT': (z, 'D'), 'DAILY': (z, 'D')}, z)
A = pd.DataFrame(ROWS); A.to_pickle('/home/claude/data833/r853.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy(); Z['NJ'] = Z.run < .5 * Z.fc
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); big = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9))
    nxt = {('lc', '15m'): '1h', ('lc', '1h'): '4h', ('sc', '1h'): '4h', ('sc', '4h'): 'daily'}[(book, tf)]
    print(f"\n{book} {tf} (next timeframe {nxt}): {len(Z):,} flips | cascade to {nxt} {Z.NEXT_casc.mean():.0%}; among the top-10% runs {Z[big].NEXT_casc.mean():.0%} | value migrated {Z.MIGR.mean():.0%}, top-10% runs {Z[big].MIGR.mean():.0%}")
    for grp, T in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"  {grp}: {len(T):,}")
        for nm, sel in ((f'{nxt} ALIGNED', T.NEXT == 'ALIGNED'), (f'{nxt} NEAR', T.NEXT == 'NEAR'), (f'{nxt} FAR', T.NEXT == 'FAR'), ('daily bull', T.DAILY == 'ALIGNED'), ('daily bear', T.DAILY.isin(['NEAR', 'FAR'])),
                        ('FORCE (breaks value)', T.FORCE == True), ('NATURAL (inside value)', T.FORCE == False)):
            a, b = T[sel], T[~sel]
            if len(a) < 20: print(f"    {nm:24s} n {len(a)}"); continue
            per = [((g[sel.loc[g.index]].FLIP - cost).mean() - (g[~sel.loc[g.index]].FLIP - cost).mean()) for pp, g in T.groupby('per') if pp not in ('2018', '2022') and sel.loc[g.index].sum() >= 10 and (~sel.loc[g.index]).sum() >= 10]
            print(f"    {nm:24s} {len(a) / len(T):4.0%} | cascade {a.NEXT_casc.mean():.0%} | migrated {a.MIGR.mean():.0%} vs {b.MIGR.mean():.0%} | no-jump {a.NJ.mean():.0%} vs {b.NJ.mean():.0%} | run {a.run.median():.1%} vs {b.run.median():.1%}"
                  f" | flip {(a.FLIP - cost).mean():+.2%} vs {(b.FLIP - cost).mean():+.2%} | C2 {(a.C2 - cost).mean():+.2%} vs {(b.C2 - cost).mean():+.2%} | flip-entry better in {sum(d > 0 for d in per)}/{len(per)} non-bear periods")
