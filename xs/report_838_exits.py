"""838: volatility / forecast take-profits and a trailing exit vs the vector exit on the expected-move top fifth (IDEOLOGY 838)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl')
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P', 'ATRP']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = (r.P, r.ATRP)
VARS = {'VEC': None, 'FC0.5': ('fc', .5), 'FC0.75': ('fc', .75), 'FC1': ('fc', 1.0), 'ATR0.5': ('atr', .5), 'ATR1': ('atr', 1.0), 'ATR1.5': ('atr', 1.5), 'ATR2': ('atr', 2.0), 'CH2': ('ch', 2.0), 'CH3': ('ch', 3.0)}
def sim(book, tf, tk, q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); reg = np.asarray(reg)
    o, h, l, c = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close')); pc = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); ia = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values; out = []
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        key = (book, tf, tk, q.index[i])
        if key not in PRED: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; e = c[i]; p, atrp = PRED[key]; row = dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p, run=h[i + 1:j + 1].max() / e - 1)
        for nm, v in VARS.items():
            x, k_ = c[j], j
            if v is not None and v[0] in ('fc', 'atr'):
                T = e * (1 + v[1] * np.expm1(p)) if v[0] == 'fc' else e * (1 + v[1] * atrp)
                for k in range(i + 1, j + 1):
                    if o[k] >= T: x, k_ = o[k], k; break
                    if h[k] >= T: x, k_ = T, k; break
            elif v is not None:
                hh = e
                for k in range(i + 1, j + 1):
                    hh = max(hh, h[k])
                    if c[k] < hh - v[1] * ia[k]: x, k_ = c[k], k; break
            row[nm] = x / e - 1; row[nm + '_n'] = k_ - i; row[nm + '_d'] = (q.index[k_] - q.index[i]).total_seconds() / 86400
        out.append(row)
    return out
rows = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    for tf in ('15m', '1h'): rows += sim('lc', tf, tk, EM.resample(b, tf, 'pre'))
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in H.items():
    if b is None or len(b) < 200: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index
    for tf in ('1h', '4h'): rows += sim('sc', tf, tk, EM.resample(b, tf, 'rth'))
A = pd.DataFrame(rows); A.to_pickle('/home/claude/data833/r838.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy()
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, G in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(G):,} trades (median run {G.run.median():.1%})")
        base = {e: (g.VEC - cost).mean() for e, g in G.groupby('era')}
        for nm in VARS:
            r = G[nm] - cost; er = {e: (g[nm] - cost).mean() for e, g in G.groupby('era')}; nb = sum(er[e] > base[e] for e in er) if nm != 'VEC' else None
            print(f"   {nm:7s} mean {r.mean():+.2%} median {r.median():+.2%} win {(r > 0).mean():.0%} | held {G[nm + '_n'].mean():.1f} bars / {G[nm + '_d'].mean():.2f} days | per day held {r.mean() / max(G[nm + '_d'].mean(), 1e-6):+.2%}"
                  f" | eras {' '.join(f'{e} {v:+.2%}' for e, v in er.items())}" + ('' if nb is None else f" | beats VEC in {nb}/{len(er)}"))
