"""840: is the expected-move top fifth a DIRECTION edge or just more volatility? Vector-exit returns per unit of risk (ATR), top fifth vs the rest."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
A = pd.read_pickle('/home/claude/data833/r838.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb')); L = L[['tk', 't', 'ATRP']]; L['t'] = pd.to_datetime(L.t)
    Z = Z.merge(L, on=['tk', 't'], how='left').dropna(subset=['ATRP']); cost = .0002 if book == 'lc' else .002; Z['net'] = Z.VEC - cost; Z['natr'] = Z.net / Z.ATRP
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    print(f"\n{book} {tf} (vector exit, after costs)")
    for nm, g in (('top fifth', Z[Z.q == 5]), ('middle 3', Z[Z.q.between(2, 4)]), ('bottom fifth', Z[Z.q == 1])):
        print(f"   {nm:12s} n {len(g):6,} | mean {g.net.mean():+.2%} | per trade mean/sd {g.net.mean() / g.net.std():+.3f} | daily ATR {g.ATRP.median():.1%} | mean in ATRs {g.natr.mean():+.3f} (median {g.natr.median():+.2f}) | win {(g.net > 0).mean():.0%}"
              f" | ATR-units by era {' '.join(f'{e} {x.natr.mean():+.2f}' for e, x in g.groupby('era'))}")
