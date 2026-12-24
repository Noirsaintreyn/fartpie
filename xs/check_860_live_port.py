"""860 live port check: expmove.weak() on historical flips vs the research values (VW_S, AV_NX, RSD, OVH) for the same flips."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
o = pickle.load(open('/home/claude/data833/r856b.pkl', 'rb')); R = pd.read_pickle('/home/claude/data833/r856_room.pkl')[['book', 'tf', 'tk', 't', 'OVH']]; M = pd.read_pickle('/home/claude/data833/r859_mkt.pkl')[['book', 'tf', 'tk', 't', 'RSD']]
for d in (R, M): d['t'] = pd.to_datetime(d.t)
x = pd.read_parquet('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/SPY_15m_2018-01-01_2026-08-15.parquet'); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
SPY = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; SPY = SPY[SPY.volume > 0]
Hh = pickle.load(open('/home/claude/data833/h1.pkl', 'rb')); rng = np.random.default_rng(3)
CC = pd.read_pickle('/home/claude/data833/r861_casc.pkl'); CC['t'] = pd.to_datetime(CC.t); NXN = {('lc', '15m'): 'N1h', ('lc', '1h'): 'N4h', ('sc', '1h'): 'N4h', ('sc', '4h'): 'ND'}
for book, tf in (('lc', '1h'), ('lc', '15m'), ('sc', '1h'), ('sc', '4h')):
    Z = o[(book, tf)].drop(columns=[c for c in ('OVH', 'RSD') if c in o[(book, tf)]]).merge(R[R.book.eq(book) & R.tf.eq(tf)][['tk', 't', 'OVH']], on=['tk', 't'], how='left').merge(M[M.book.eq(book) & M.tf.eq(tf)][['tk', 't', 'RSD']], on=['tk', 't'], how='left')
    nm = NXN[(book, tf)]; Z = Z.merge(CC[CC.book.eq(book) & CC.tf.eq(tf)][['tk', 't', f'{nm}_AL', f'{nm}_TRIG']], on=['tk', 't'], how='left'); Z['REACH'] = np.where(Z[f'{nm}_AL'].eq(False), np.expm1(Z.BASE) / Z[f'{nm}_TRIG'].clip(lower=1e-4), np.inf)
    T = Z[Z.top]; tks = rng.choice(T.tk.unique(), min(12, T.tk.nunique()), replace=False); cut = EM.WEAK_CUT[(book, tf)]; agree = {k: [] for k in ('vwap', 'avwap', 'rsd', 'ovh', 'reach')}; nflip = 0
    for tk in tks:
        if book == 'lc':
            f = glob.glob(f'/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/{tk}_15m_*.parquet')
            if not f: continue
            b = pd.read_parquet(f[0]); b['datetime'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
            b = b.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; z = dn(D6[tk]); q = EM.resample(b, tf, 'pre')
        else:
            b = Hh.get(tk)
            if b is None or tk not in ALL: continue
            b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; z = dn(ALL[tk]); q = EM.resample(b, tf, 'rth')
        DF = EM.daily_feats(z)
        for r in T[T.tk == tk].sample(min(8, (T.tk == tk).sum()), random_state=1).itertuples():
            if r.t not in q.index: continue
            i = q.index.get_loc(r.t); zz = z[z.index < r.t.normalize()]
            if len(zz) < 220: continue
            d = {**DF.loc[zz.index[-1], EM.DFEAT].to_dict(), **EM.daily_extras(zz)}
            w = EM.weak(book, tf, q, i, d, spy=SPY, run=float(np.expm1(r.BASE))); fl = set(w['flags']); unk = set(w['unknown']); nflip += 1
            agree['vwap'].append(('below session VWAP' in fl) == (r.VW_S < 0))
            if 'below the next-timeframe regime AVWAP' not in unk and r.AV_NX == r.AV_NX: agree['avwap'].append(('below the next-timeframe regime AVWAP' in fl) == (r.AV_NX < 0))
            if 'weaker than SPY since the open' not in unk and r.RSD == r.RSD: agree['rsd'].append(('weaker than SPY since the open' in fl) == (r.RSD < cut['rsd']))
            if 'expected move short of the next-timeframe trigger' not in unk and r.REACH == r.REACH: agree['reach'].append(('expected move short of the next-timeframe trigger' in fl) == (r.REACH < cut['reach']))
            if 'heavy overhead volume' not in unk and r.OVH == r.OVH: agree['ovh'].append(('heavy overhead volume' in fl) == (r.OVH > cut['ovh']))
    print(f"{book} {tf}: {nflip} flips checked | agreement with research: " + ' | '.join(f"{k} {np.mean(v):.0%} (n {len(v)})" for k, v in agree.items()))
