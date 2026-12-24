"""863: REACH (forecast run / distance to the next-tf trigger, lowest fifth by trailing cut; 0 if the next tf is already bull) as a 5th weak flag on the 1h / 4h books."""
import pickle, numpy as np, pandas as pd
o56 = pickle.load(open('/home/claude/data833/r856b.pkl', 'rb')); R = pd.read_pickle('/home/claude/data833/r856_room.pkl')[['book', 'tf', 'tk', 't', 'OVH']]; M = pd.read_pickle('/home/claude/data833/r859_mkt.pkl')[['book', 'tf', 'tk', 't', 'RSD']]
C = pd.read_pickle('/home/claude/data833/r861_casc.pkl')
for d in (R, M, C): d['t'] = pd.to_datetime(d.t)
def trail(T, s, q, low):
    cut = pd.Series(np.nan, index=T.index)
    for mo in sorted(T.t.dt.to_period('M').unique()):
        ms = mo.to_timestamp(); ref = s[(T.t < ms) & (T.t >= ms - pd.DateOffset(months=12))].dropna(); idx = T.index[T.t.dt.to_period('M') == mo]
        if len(ref) >= 50: cut.loc[idx] = ref.quantile(q)
    return (s < cut) if low else (s > cut)
NX = {('lc', '1h'): 'N4h', ('sc', '1h'): 'N4h', ('sc', '4h'): 'ND', ('lc', '15m'): 'N1h'}
for (book, tf), nm in NX.items():
    Z = o56[(book, tf)]; Z = Z.drop(columns=[c for c in ('OVH', 'RSD') if c in Z]).merge(R[R.book.eq(book) & R.tf.eq(tf)][['tk', 't', 'OVH']], on=['tk', 't'], how='left').merge(M[M.book.eq(book) & M.tf.eq(tf)][['tk', 't', 'RSD']], on=['tk', 't'], how='left')
    Z = Z.merge(C[C.book.eq(book) & C.tf.eq(tf)][['tk', 't', f'{nm}_AL', f'{nm}_TRIG']], on=['tk', 't'], how='left')
    T = Z[Z.top].copy().reset_index(drop=True); T['REACH'] = np.where(T[f'{nm}_AL'].eq(False), np.expm1(T.BASE) / T[f'{nm}_TRIG'].clip(lower=1e-4), np.nan)
    F = pd.DataFrame({'belowVWAP': T.VW_S < 0, 'belowAVWAP': T.AV_NX < 0, 'weak_vs_mkt': trail(T, T.RSD, .2, True), 'overhead': trail(T, T.OVH, .8, False), 'low_reach': trail(T, T.REACH, .2, True)}).fillna(False)
    T['s4'] = F.drop(columns='low_reach').sum(axis=1); T['s5'] = F.sum(axis=1); nb = [p for p in sorted(T.per.unique()) if p not in ('2018', '2022')]
    print(f"\n{book} {tf}: top fifth {len(T):,} | low reach {F.low_reach.mean():.0%} (with below-AVWAP {(F.low_reach & F.belowAVWAP).sum() / max(F.low_reach.sum(), 1):.0%} of them) | low-reach flips {T[F.low_reach].net.mean():+.2%} vs rest {T[~F.low_reach].net.mean():+.2%}")
    print('   by 5-flag score: ' + ' | '.join(f"{s}: {len(g) / len(T):.0%} {g.net.mean():+.2%}" for s, g in T.groupby('s5')))
    for nmS, thr in (('4 flags, skip >= 2', ('s4', 2)), ('5 flags, skip >= 2', ('s5', 2)), ('5 flags, skip >= 3', ('s5', 3))):
        bad = T[thr[0]] >= thr[1]; G = T[~bad]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in T.groupby('era')]); gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean(); pp = [p for p in nb if p in gp.index and p in sp.index]
        print(f"   {nmS}: skips {bad.mean():4.0%} (those {T[bad].net.mean():+.2%}) | kept {G.net.mean():+.2%} C2 {G.C2n.mean():+.2%} vs stricter {strict.net.mean():+.2%} C2 {strict.C2n.mean():+.2%} | beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)}"
              f" | {' '.join(f'{p} {gp[p]:+.2%}/{sp.get(p, np.nan):+.2%}' for p in sorted(gp.index))}")
