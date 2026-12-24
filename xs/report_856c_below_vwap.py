"""856c: flips BELOW the VWAP anchored at the higher-timeframe regime start / below session VWAP (sign threshold 0, no fitting): skip as a gate vs a stricter cutoff (IDEOLOGY 856b)."""
import pickle, numpy as np, pandas as pd
out = pickle.load(open('/home/claude/data833/r856b.pkl', 'rb'))
for (book, tf), Z in out.items():
    T = Z[Z.top].copy(); nb = [p for p in sorted(T.per.unique()) if p not in ('2018', '2022')]
    print(f"\n{book} {tf}: top fifth {len(T):,}")
    for nm, bad in (('below session VWAP', T.VW_S < 0), ('below weekly VWAP', T.VW_W < 0), ('below next-tf regime AVWAP', T.AV_NX < 0), ('below daily regime AVWAP', T.AV_D < 0),
                    ('below both AVWAPs', (T.AV_NX < 0) & (T.AV_D < 0))):
        bad = bad.fillna(False); G = T[~bad]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in T.groupby('era')])
        gp, sp, bp = G.groupby('per').net.mean(), strict.groupby('per').net.mean(), T[bad].groupby('per').net.mean()
        pp = [p for p in nb if p in sp.index and p in gp.index]
        print(f"   {nm:27s} {bad.mean():4.0%} of top fifth | those {T[bad].net.mean():+.2%} vs rest {G.net.mean():+.2%} (rest better {sum(gp.get(p, 0) > bp.get(p, 9) for p in pp if (bad & T.per.eq(p)).sum() >= 10)}/{sum((bad & T.per.eq(p)).sum() >= 10 for p in pp)})"
              f" | skip them: {G.net.mean():+.2%} vs stricter {strict.net.mean():+.2%}, C2 {G.C2n.mean():+.2%} vs {strict.C2n.mean():+.2%}, beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)}")
