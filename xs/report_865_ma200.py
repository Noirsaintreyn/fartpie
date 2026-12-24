"""865: vector flips by 200 MA state (stock books) (IDEOLOGY 865)."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
R = pd.read_pickle('/home/claude/data833/r865_ma.pkl'); R['t'] = pd.to_datetime(R.t)
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
def by(Z, col, order, label):
    cells = []
    for s in order:
        g = Z[Z[col] == s]
        if len(g) < 30: cells.append(f"{s} n/a"); continue
        cells.append(f"{s} {len(g) / len(Z):.0%}: flip {g.net.mean():+.2%} C2 {g.C2n.mean():+.2%} run {g.run.median():.1%}")
    print(f"   {label:28s} " + ' | '.join(cells))
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(R[R.book.eq(book) & R.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    cost = .0002 if book == 'lc' else .002; Z = Z[Z.MA.notna()].copy(); Z['DLAB'] = np.where(Z.D_X5 == True, 'daily cross <5d', np.where(Z.D_ABOVE == True, 'daily above', np.where(Z.D_ABOVE == False, 'daily below', None)))
    print(f"\n{'=' * 18} {book} {tf}: {len(Z):,} flips with a 200 MA")
    for nm, S in (('all flips', Z), ('top fifth', Z[Z.top])):
        by(S, 'MA', ['BELOW', 'DOUBLE', 'ABOVE'], f'{nm}, {tf} 200 SMA'); by(S, 'MAE', ['BELOW', 'DOUBLE', 'ABOVE'], f'{nm}, {tf} 200 EMA'); by(S, 'DLAB', ['daily below', 'daily cross <5d', 'daily above'], f'{nm}, daily 200 SMA')
        pp = nb(S.per.unique()); m = {s: S[S.MA == s].groupby('per').net.mean() for s in ('BELOW', 'DOUBLE', 'ABOVE')}
        print(f"      by period (flip entry) " + ' | '.join(f"{s}: " + ' '.join(f"{p} {m[s].get(p, np.nan):+.2%}" for p in sorted(S.per.unique())) for s in m))
        print(f"      DOUBLE beats BELOW {sum(m['DOUBLE'].get(p, -9) > m['BELOW'].get(p, 9) for p in pp)}/{len(pp)}, beats ABOVE {sum(m['DOUBLE'].get(p, -9) > m['ABOVE'].get(p, 9) for p in pp)}/{len(pp)}; ABOVE beats BELOW {sum(m['ABOVE'].get(p, -9) > m['BELOW'].get(p, 9) for p in pp)}/{len(pp)}")
        B = S[S.MA == 'BELOW']; ent = B.MAENT.notna()
        print(f"      MA-ENTRY on BELOW flips: {ent.mean():.0%} get a cross back above before the exit | those at the cross {(B[ent].MAENT - cost).mean():+.2%} vs the same flips at the flip {B[ent].net.mean():+.2%} | flips with no cross {B[~ent].net.mean():+.2%}")
    T = Z[Z.top]; pp = nb(T.per.unique())
    for nm, bad in (('skip BELOW', T.MA == 'BELOW'), ('skip not-DOUBLE', T.MA != 'DOUBLE'), ('skip daily below', T.D_ABOVE == False)):
        G = T[~bad.fillna(False)]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in T.groupby('era')]); gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean(); q = [p for p in pp if p in gp.index and p in sp.index]
        print(f"   top-fifth gate {nm:17s} keeps {len(G) / len(T):4.0%}: {G.net.mean():+.2%} C2 {G.C2n.mean():+.2%} vs stricter {strict.net.mean():+.2%} C2 {strict.C2n.mean():+.2%} | beats stricter {sum(gp[p] > sp[p] for p in q)}/{len(q)}")
