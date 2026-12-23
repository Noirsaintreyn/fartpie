"""844b: STACK + C2 vs C2 by YEAR, bear years (2018, 2022) shown apart (Rey: "2022 was a bear market so we can't weight it equally")."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
A = pd.read_pickle('/home/claude/data833/r844.pkl')
for (book, tf), Z in A.groupby(['book', 'tf']):
    cost = .0002 if book == 'lc' else .002; Z = Z.copy()
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); T = Z[Z.q == 5].copy(); st = T.SCORE >= 4
    T['C2n'] = T.C2 - cost; T['yr'] = T.t.dt.year
    print(f"\n{book} {tf} top fifth, mean net per trade by year: STACK + C2 vs C2 (n stack)")
    rows = []
    for y, g in T.groupby('yr'):
        a, b = g[st.loc[g.index]].C2n.dropna(), g.C2n.dropna()
        rows.append((y, a.mean(), b.mean(), len(a)))
        print(f"   {y}{' (bear)' if y in (2018, 2022) else '       '} {a.mean():+.2%} vs {b.mean():+.2%}  (n {len(a)})  {'better' if a.mean() > b.mean() else 'worse'}")
    nb = [r for r in rows if r[0] not in (2018, 2022) and r[3] >= 15]
    ex = T[~T.yr.isin([2018, 2022])]; se = ex.SCORE >= 4
    print(f"   excluding 2018 and 2022: better in {sum(r[1] > r[2] for r in nb)} of {len(nb)} years with n >= 15 | pooled {ex[se].C2n.dropna().mean():+.2%} vs {ex.C2n.dropna().mean():+.2%}"
          f" | stack trades {se.mean():.0%} of top fifth")
