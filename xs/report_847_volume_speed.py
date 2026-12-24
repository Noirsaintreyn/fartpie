"""847: volume speed / volume at the flip / price momentum vs no-jump false breaks (IDEOLOGY 847)."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
D = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb')); A, SQ = D['A'], D['SQ']; B = A[A.side == 1]
lv = SQ[B.index.values, :, 2]; B = B.assign(VSPEED=lv[:, -3:].mean(1) - lv[:, -10:-3].mean(1), MOM3=SQ[B.index.values, -3:, 0].sum(1))
C = pd.read_pickle('/home/claude/data833/r842.pkl')[['book', 'tf', 'tk', 't', 'FLIP', 'C2 +0.5 ATR']].rename(columns={'C2 +0.5 ATR': 'C2'})
out = []
for (book, tf), g in B.groupby(['book', 'tf']):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12'])[['tk', 't', 'P']].dropna()
    out.append(g.merge(L, on=['tk', 't']).merge(C[(C.book == book) & (C.tf == tf)].drop(columns=['book', 'tf']), on=['tk', 't']))
Z0 = pd.concat(out, ignore_index=True)
TELLS = {'volume speeding up (vs fading)': (lambda z: z.VSPEED > .5, lambda z: z.VSPEED < 0), 'flip bar >= 2x volume (vs <= 1x)': (lambda z: z.FVOL >= 2, lambda z: z.FVOL <= 1),
         'price momentum > 1 ATR in 3 bars': (lambda z: z.MOM3 > 1, lambda z: z.MOM3 <= 1)}
for (book, tf), Z in Z0.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy(); Z['NJ'] = Z.run < .5 * np.expm1(Z.P)
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, T in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(T):,} (no-jump {T.NJ.mean():.0%})")
        for nm, (fy, fn) in TELLS.items():
            y, n = T[fy(T)], T[fn(T)]
            per = [(pp, (g[fy(g)].C2 - cost).mean() - (g[fn(g)].C2 - cost).mean(), g[fy(g)].NJ.mean() - g[fn(g)].NJ.mean()) for pp, g in T.groupby('per')
                   if fy(g).sum() >= 10 and fn(g).sum() >= 10 and pp not in ('2018', '2022')]
            print(f"   {nm:34s} on {len(y) / len(T):4.0%} vs {len(n) / len(T):4.0%} | no-jump {y.NJ.mean():.0%} vs {n.NJ.mean():.0%} | flip entry {(y.FLIP - cost).mean():+.2%} vs {(n.FLIP - cost).mean():+.2%}"
                  f" | C2 {(y.C2 - cost).mean():+.2%} vs {(n.C2 - cost).mean():+.2%} | non-bear periods: C2 better {sum(d > 0 for _, d, _ in per)}/{len(per)}, fewer no-jumps {sum(e < 0 for _, _, e in per)}/{len(per)}")
