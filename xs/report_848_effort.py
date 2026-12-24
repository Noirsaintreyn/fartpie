"""848: volume relative to volatility (effort vs result) vs no-jump false breaks (IDEOLOGY 848)."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
D = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb')); A, SQ = D['A'], D['SQ']; B = A[A.side == 1]; S = SQ[B.index.values]
vm3 = np.exp(S[:, -3:, 2]).sum(1); rg3 = np.clip(S[:, -3:, 1], 1e-3, None).sum(1)
B = B.assign(EFF1=np.log(B.FVOL.clip(lower=1e-3)) - np.log(B.FRNG.clip(lower=1e-3)), EFF3=np.log(vm3) - np.log(rg3))
C = pd.read_pickle('/home/claude/data833/r842.pkl')[['book', 'tf', 'tk', 't', 'FLIP', 'C2 +0.5 ATR']].rename(columns={'C2 +0.5 ATR': 'C2'}); out = []
for (book, tf), g in B.groupby(['book', 'tf']):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L.assign(P=P['R12'])[['tk', 't', 'P']].dropna()
    out.append(g.merge(L, on=['tk', 't']).merge(C[(C.book == book) & (C.tf == tf)].drop(columns=['book', 'tf']), on=['tk', 't']))
Z0 = pd.concat(out, ignore_index=True)
for (book, tf), Z in Z0.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy(); Z['NJ'] = Z.run < .5 * np.expm1(Z.P)
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    for grp, T in (('TOP FIFTH', Z[Z.q == 5]), ('all flips', Z)):
        print(f"\n{book} {tf} {grp}: {len(T):,} (no-jump {T.NJ.mean():.0%})")
        for col, nm in (('EFF1', 'flip bar: volume per range'), ('EFF3', 'last 3 bars: volume per range')):
            t3 = T.groupby('era')[col].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False)); lo, mi, hi = T[t3 == 0], T[t3 == 1], T[t3 == 2]
            per = []
            for pp, g in T.groupby('per'):
                tt = t3.loc[g.index]
                if pp in ('2018', '2022') or (tt == 0).sum() < 10 or (tt == 2).sum() < 10: continue
                per.append(((g[tt == 0].C2 - cost).mean() - (g[tt == 2].C2 - cost).mean(), g[tt == 0].NJ.mean() - g[tt == 2].NJ.mean()))
            print(f"   {nm:30s} LOW (easy) / mid / HIGH (absorbed): no-jump {lo.NJ.mean():.0%} / {mi.NJ.mean():.0%} / {hi.NJ.mean():.0%} | flip entry {(lo.FLIP - cost).mean():+.2%} / {(mi.FLIP - cost).mean():+.2%} / {(hi.FLIP - cost).mean():+.2%}"
                  f" | C2 {(lo.C2 - cost).mean():+.2%} / {(mi.C2 - cost).mean():+.2%} / {(hi.C2 - cost).mean():+.2%} | non-bear periods LOW better {sum(d > 0 for d, _ in per)}/{len(per)}, fewer no-jumps {sum(e < 0 for _, e in per)}/{len(per)}")
