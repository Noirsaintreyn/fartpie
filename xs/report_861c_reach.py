"""861c: REACH = forecast run / distance to the next timeframe's trigger. Inside the top fifth (next tf not bull): money by reach, and skip low-reach vs stricter."""
import pickle, numpy as np, pandas as pd
C = pd.read_pickle('/home/claude/data833/r861_casc.pkl'); C['t'] = pd.to_datetime(C.t)
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
for (book, tf), nxs in {('lc', '15m'): ['N30', 'N45', 'N1h'], ('lc', '1h'): ['N4h'], ('sc', '1h'): ['N4h'], ('sc', '4h'): ['ND']}.items():
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(C[C.book.eq(book) & C.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    for nm in nxs:
        T = Z[Z.top & Z[f'{nm}_AL'].eq(False)].copy(); T['REACH'] = np.expm1(T.BASE) / T[f'{nm}_TRIG'].clip(lower=1e-4)
        q = pd.qcut(T.REACH.rank(method='first'), 5, labels=False); m = T.groupby(q).net.mean(); cs = T.groupby(q)[f'{nm}_CASC'].mean()
        lo = q == 0; G = T[~lo]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in T.groupby('era')]); gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean(); pp = [p for p in nb(gp.index) if p in sp.index]
        hi_lo = [T[(q == 4) & T.per.eq(p)].net.mean() > T[(q == 0) & T.per.eq(p)].net.mean() for p in nb(T.per.unique()) if ((q == 4) & T.per.eq(p)).sum() >= 10 and ((q == 0) & T.per.eq(p)).sum() >= 10]
        print(f"{book} {tf} -> {nm[1:]} ({len(T):,} top-fifth flips, next tf not bull): reach median {T.REACH.median():.2f}x | by reach fifth (low..high) money {' '.join(f'{v:+.2%}' for v in m.values)}, cascade {' '.join(f'{v:.0%}' for v in cs.values)}"
              f" | high > low {sum(hi_lo)}/{len(hi_lo)} | skip lowest-reach fifth: {G.net.mean():+.2%} vs stricter {strict.net.mean():+.2%}, beats {sum(gp[p] > sp[p] for p in pp)}/{len(pp)}")
