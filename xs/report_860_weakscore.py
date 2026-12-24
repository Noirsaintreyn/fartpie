"""860: weak-flip score = below session VWAP + below next-tf regime AVWAP + weak vs market today + overhead supply (IDEOLOGY 860)."""
import pickle, numpy as np, pandas as pd
o56 = pickle.load(open('/home/claude/data833/r856b.pkl', 'rb')); R = pd.read_pickle('/home/claude/data833/r856_room.pkl')[['book', 'tf', 'tk', 't', 'OVH']]; M = pd.read_pickle('/home/claude/data833/r859_mkt.pkl')[['book', 'tf', 'tk', 't', 'RSD']]
for d in (R, M): d['t'] = pd.to_datetime(d.t)
def trail(T, c, q, low):
    cut = pd.Series(np.nan, index=T.index)
    for mo in sorted(T.t.dt.to_period('M').unique()):
        ms = mo.to_timestamp(); ref = T[(T.t < ms) & (T.t >= ms - pd.DateOffset(months=12))][c].dropna(); idx = T.index[T.t.dt.to_period('M') == mo]
        if len(ref) >= 50: cut.loc[idx] = ref.quantile(q)
    return (T[c] < cut) if low else (T[c] > cut)
for (book, tf), Z in o56.items():
    Z = Z.drop(columns=[c for c in ('OVH', 'RSD') if c in Z]).merge(R[R.book.eq(book) & R.tf.eq(tf)][['tk', 't', 'OVH']], on=['tk', 't'], how='left').merge(M[M.book.eq(book) & M.tf.eq(tf)][['tk', 't', 'RSD']], on=['tk', 't'], how='left')
    T = Z[Z.top].copy().reset_index(drop=True)
    F = pd.DataFrame({'belowVWAP': T.VW_S < 0, 'belowAVWAP': T.AV_NX < 0, 'weak_vs_mkt': trail(T, 'RSD', .2, True), 'overhead': trail(T, 'OVH', .8, False)}).fillna(False)
    T['score'] = F.sum(1); T['strict_split'] = np.where(T.t.dt.year.between(2019, 2021), 'train 19-21', 'test 18+22+')
    nb = [p for p in sorted(T.per.unique()) if p not in ('2018', '2022')]
    print(f"\n{book} {tf}: top fifth {len(T):,} | flag rates " + ' '.join(f'{c} {F[c].mean():.0%}' for c in F) + ' | by score: ' + ' | '.join(f"{s}: {len(g) / len(T):.0%} {g.net.mean():+.2%}" for s, g in T.groupby('score')))
    for thr in (1, 2):
        bad = T.score >= thr; G = T[~bad]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in T.groupby('era')])
        gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean(); pp = [p for p in nb if p in gp.index and p in sp.index]
        sg, ss = G.groupby('strict_split').net.mean(), strict.groupby('strict_split').net.mean()
        print(f"   skip score >= {thr}: skips {bad.mean():4.0%} | skipped {T[bad].net.mean():+.2%} | kept {G.net.mean():+.2%} C2 {G.C2n.mean():+.2%} vs stricter {strict.net.mean():+.2%} C2 {strict.C2n.mean():+.2%}"
              f" | beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)} | strict split: " + ' '.join(f"{k} {sg[k]:+.2%} vs {ss.get(k, np.nan):+.2%}" for k in sg.index)
              + f" | {' '.join(f'{p} {gp[p]:+.2%}/{sp.get(p, np.nan):+.2%}' for p in sorted(gp.index))}")
