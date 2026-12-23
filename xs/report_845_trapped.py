"""845: trapped traders on the expected-move flips (IDEOLOGY 845)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
PRED = {}
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12']).dropna(subset=['P'])
    for r in L[['tk', 't', 'P']].itertuples(): PRED[(book, tf, r.tk, pd.Timestamp(r.t))] = r.P
def sim(book, tf, tk, q):
    reg = np.asarray(EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))[0])
    o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume')); pc = np.r_[np.nan, c[:-1]]
    ia = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values; vm = pd.Series(v).rolling(20).median().shift(1).values; out = []
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        p = PRED.get((book, tf, tk, q.index[i]))
        if p is None or i < 80: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; bs = i - 1
        while bs > 0 and reg[bs] == -1: bs -= 1
        leg = np.arange(bs + 1, i) if i - 1 > bs else np.array([i])
        kl = leg[np.argmin(l[leg])]; ts = bool(vm[kl] > 0 and v[kl] >= 2 * vm[kl])
        w = np.arange(i - 60, i); tb = bool(v[w][c[w] > c[i]].sum() >= .5 * v[w].sum())
        rng = h[i] - l[i]; tf_ = bool(vm[i] > 0 and v[i] >= 2 * vm[i] and rng > 0 and (c[i] - l[i]) / rng < .5)
        hit = np.where(c[i + 1:j] >= c[i] + .5 * ia[i])[0]; k2 = i + 1 + hit[0] if len(hit) else None
        out.append(dict(book=book, tf=tf, tk=tk, t=q.index[i], P=p, fc=np.expm1(p), run=h[i + 1:j + 1].max() / c[i] - 1, FLIP=c[j] / c[i] - 1, C2=(c[j] / c[k2] - 1) if k2 is not None else np.nan,
                        TS=ts, TB=tb, TF=tf_))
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
A = pd.DataFrame(rows); A['GOOD'] = A.TS & ~A.TB & ~A.TF; A.to_pickle('/home/claude/data833/r845.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy(); Z['NOJUMP'] = Z.run < .5 * Z.fc
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, T in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(T):,}")
        for k, sgn in (('TS', '+'), ('TB', '-'), ('TF', '-'), ('GOOD', '+')):
            a, b_ = T[T[k]], T[~T[k]]
            per = [(pp, (g[g[k]].FLIP - cost).mean() - (g[~g[k]].FLIP - cost).mean()) for pp, g in T.groupby('per') if g[k].sum() >= 10 and pp not in ('2018', '2022')]
            ok = sum((d > 0) == (sgn == '+') for _, d in per)
            print(f"   {k:4s}({sgn}) on {T[k].mean():4.0%} | no-jump {a.NOJUMP.mean():.0%} vs {b_.NOJUMP.mean():.0%} | flip entry {(a.FLIP - cost).mean():+.2%} vs {(b_.FLIP - cost).mean():+.2%}"
                  f" | C2 {(a.C2 - cost).mean():+.2%} vs {(b_.C2 - cost).mean():+.2%} | right sign in {ok}/{len(per)} non-bear periods")
        c2 = (T.C2 - cost); gc = T[T.GOOD]
        per = [(pp, (g[g.GOOD].C2 - cost).mean() - (g.C2 - cost).mean()) for pp, g in T.groupby('per') if g.GOOD.sum() >= 10 and pp not in ('2018', '2022')]
        print(f"   GOOD + C2 {(gc.C2 - cost).mean():+.2%} (trades {gc.C2.notna().sum() / len(T):.0%}) vs C2 {c2.mean():+.2%} | better in {sum(d > 0 for _, d in per)}/{len(per)} non-bear periods"
              f" | 2018 / 2022: {' '.join(f'{pp} {(g[g.GOOD].C2 - cost).mean():+.2%} vs {(g.C2 - cost).mean():+.2%}' for pp, g in T.groupby('per') if pp in ('2018', '2022'))}")
