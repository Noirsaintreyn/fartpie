"""846: REAL = progress of 25% of the flip's own expected move (IDEOLOGY 846)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
RULES = {'FLIP': None, 'C2': 'atr', 'REAL10': .10, 'REAL25': .25, 'REAL50': .50}
def sim(book, tf, tk, q):
    reg = np.asarray(EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))[0])
    h, l, c = (q[k].values.astype(float) for k in ('high', 'low', 'close')); pc = np.r_[np.nan, c[:-1]]
    ia = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values; out = []
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        p = PRED.get((book, tf, tk, q.index[i]))
        if p is None: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; fc = max(np.expm1(p), 0); row = dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p, fc=fc, run=h[i + 1:j + 1].max() / c[i] - 1)
        for nm, r in RULES.items():
            if r is None: k = i
            else:
                lvl = c[i] + .5 * ia[i] if r == 'atr' else c[i] * (1 + r * fc); hit = np.where(c[i + 1:j] >= lvl)[0]; k = i + 1 + hit[0] if len(hit) else None
            row[nm] = (c[j] / c[k] - 1) if k is not None else np.nan; row[nm + '_k'] = (k - i) if k is not None else np.nan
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
A = pd.DataFrame(rows); A.to_pickle('/home/claude/data833/r846.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy(); Z['NOJUMP'] = Z.run < .5 * Z.fc
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, T in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(T):,} flips (no-jump {T.NOJUMP.mean():.0%})")
        c2tot = (T.C2 - cost).sum(); c2p = {pp: (g.C2 - cost).mean() for pp, g in T.groupby('per')}
        for nm in RULES:
            r = T[nm] - cost; tk_ = r.notna()
            per = {pp: (g[nm] - cost).mean() for pp, g in T.groupby('per')}; nb = [pp for pp in per if pp not in ('2018', '2022')]
            better = sum(per[pp] > c2p[pp] for pp in nb)
            print(f"   {nm:7s} taken {tk_.mean():4.0%} | no-jump among taken {T[tk_].NOJUMP.mean():4.0%} | winners {(r > 0).sum() / max(tk_.sum(), 1):4.0%} | mean {r.mean():+.2%} | total {r.sum() / c2tot:5.0%} of C2"
                  f" | median bars to confirm {T[nm + '_k'].median():.0f}" + ('' if nm in ('FLIP', 'C2') else f" | beats C2 in {better}/{len(nb)} non-bear periods")
                  + f" | bear yrs {' '.join(f'{pp} {per[pp]:+.2%}' for pp in per if pp in ('2018', '2022'))}")
