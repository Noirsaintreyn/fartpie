"""842: confirmation entries on the expected-move flips (IDEOLOGY 842)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
RULES = {'FLIP': None, 'C1 high': ('hi', 0), 'C2 +0.5 ATR': ('atr', .5), 'C3 +1 ATR': ('atr', 1.0)}
def sim(book, tf, tk, q):
    reg = np.asarray(EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))[0])
    h, l, c = (q[k].values.astype(float) for k in ('high', 'low', 'close')); pc = np.r_[np.nan, c[:-1]]
    ia = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values; out = []
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        p = PRED.get((book, tf, tk, q.index[i]))
        if p is None: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; row = dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p)
        for nm, r in RULES.items():
            if r is None: k = i
            else:
                lvl = h[i] if r[0] == 'hi' else c[i] + r[1] * ia[i]; hit = np.where(c[i + 1:j] > lvl)[0] if r[0] == 'hi' else np.where(c[i + 1:j] >= lvl)[0]
                k = i + 1 + hit[0] if len(hit) else None
            row[nm] = (c[j] / c[k] - 1) if k is not None else np.nan; row[nm + '_d'] = (q.index[j] - q.index[k]).total_seconds() / 86400 if k is not None else np.nan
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
A = pd.DataFrame(rows); A.to_pickle('/home/claude/data833/r842.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy()
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, G in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(G):,} flips")
        b0 = {e: (g.FLIP - cost).mean() for e, g in G.groupby('era')}; tot0 = (G.FLIP - cost).sum()
        for nm in RULES:
            r = (G[nm] - cost).dropna(); er = {e: (g[nm] - cost).dropna().mean() for e, g in G.groupby('era')}; nb = sum(er[e] > b0[e] for e in er)
            print(f"   {nm:12s} taken {r.size / len(G):4.0%} | mean {r.mean():+.2%} | win {(r > 0).mean():.0%} | total {r.sum() / tot0:5.0%} of flip-entry total | per day held {r.mean() / G[nm + '_d'].mean():+.3%}"
                  f" | eras {' '.join(f'{e} {v:+.2%}' for e, v in er.items())}" + ('' if nm == 'FLIP' else f" | beats flip entry in {nb}/{len(er)}"))
