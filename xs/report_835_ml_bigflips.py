"""835: gradient-boosted trees vs the live ridge on the expected-move flips (IDEOLOGY 835)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
A = pd.read_pickle('/home/claude/data833/flips834.pkl')
def oos(L, kind, months=12, minn=150):
    P = pd.Series(np.nan, index=L.index); mon = L.t.dt.to_period('M'); X = EM._X(L); y = np.log1p(L.run); ok = X.notna().all(axis=1) & y.notna()
    for m in sorted(mon.unique()):
        ms = m.to_timestamp(); tr = ok & (L.exit < ms) & (L.t >= ms - pd.DateOffset(months=months)); te = (mon == m) & X.notna().all(axis=1)
        if tr.sum() < minn or not te.any(): continue
        if kind == 'ridge':
            mdl = EM.fit(L, ms, months, minn); P[te] = np.c_[np.ones(te.sum()), (X[te].values - np.array(mdl['mu'])) / np.array(mdl['sd'])] @ np.array(mdl['beta'])
        else:
            g = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0, random_state=0)
            g.fit(X[tr].values, y[tr].values); P[te] = g.predict(X[te].values)
    return P
def score(Z, col):
    Z = Z.copy(); Z['q'] = Z.groupby('era')[col].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    top, bot = Z[Z.q == 5], Z[Z.q == 1]; eras = {e: spearmanr(g[col], g.run)[0] for e, g in Z.groupby('era') if len(g) >= 30}
    return dict(rho=spearmanr(Z[col], Z.run)[0], eras=eras, catch=Z[Z.big].q.eq(5).mean(), top=top.run.median(), bot=bot.run.median(), p30=(top.run >= .3).mean(), p100=(top.run >= 1).mean(), p2=(top.run >= .02).mean())
for (book, tf), L in A.groupby(['book', 'tf']):
    L = L.reset_index(drop=True); L['R'] = oos(L, 'ridge'); L['G'] = oos(L, 'gbt'); Z = L.dropna(subset=['R', 'G']).copy()
    Z['B'] = Z.R.rank(pct=True) + Z.G.rank(pct=True)
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['big'] = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9))
    print(f"{book} {tf}: scored {len(Z):,}")
    for nm, col in (('ridge', 'R'), ('trees', 'G'), ('blend', 'B')):
        s = score(Z, col); ex = f"+2% {s['p2']:.0%}" if book == 'lc' else f"+30% {s['p30']:.0%} +100% {s['p100']:.0%}"
        print(f"   {nm:5s} rho {s['rho']:+.3f} [{' '.join(f'{e} {v:+.2f}' for e, v in s['eras'].items())}] | catch {s['catch']:.0%} | median top {s['top']:.1%} vs bottom {s['bot']:.1%} | top fifth {ex}")
