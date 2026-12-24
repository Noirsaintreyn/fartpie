"""854: HTF regime / force inputs and a cascade ('travel') model for the expected-move ranking (IDEOLOGY 854)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
F = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; F = F[F.side == 1]
H = pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't', 'NEXT', 'DAILY', 'FORCE', 'NEXT_casc', 'C2']]
A = F.merge(H, on=['book', 'tf', 'tk', 't'], how='inner')
A['H_AL'] = (A.NEXT == 'ALIGNED').astype(float); A['H_NE'] = (A.NEXT == 'NEAR').astype(float); A['D_BU'] = (A.DAILY == 'ALIGNED').astype(float); A['FOR'] = A.FORCE.astype(float)
HT = ['H_AL', 'H_NE', 'D_BU', 'FOR']
def X_of(L, extra):
    X = EM._X(L).values
    return np.c_[X, L[extra].values.astype(float)] if extra else X
def zs(a, b):
    mu, sd = a.mean(0), a.std(0); sd[sd == 0] = 1; return (a - mu) / sd, (b - mu) / sd
for (book, tf), L in A.groupby(['book', 'tf']):
    L = L.reset_index(drop=True); y = np.log1p(L.run.values); cas = L.NEXT_casc.astype(float).values; mon = L.t.dt.to_period('M'); cost = .0002 if book == 'lc' else .002
    Xb, Xh = X_of(L, []), X_of(L, HT); ok = np.isfinite(Xh).all(1) & np.isfinite(y) & np.isfinite(cas)
    P = {k: np.full(len(L), np.nan) for k in ('BASE', 'HTF', 'TRAVEL')}
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values & ok; tb = (mon == mo).values & ok
        if tr.sum() < 150 or not tb.any(): continue
        for k, X in (('BASE', Xb), ('HTF', Xh)):
            a, b = zs(X[tr], X[tb]); Az = np.c_[np.ones(len(a)), a]; P[k][tb] = np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr])
        a, b = zs(Xh[tr], Xh[tb])
        if 0 < cas[tr].mean() < 1: P['TRAVEL'][tb] = LogisticRegression(C=1.0, max_iter=500).fit(a, cas[tr]).decision_function(b)
    Z = L.assign(**P).dropna(subset=list(P)); Z['BLEND'] = Z.HTF.rank(pct=True) + Z.TRAVEL.rank(pct=True)
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era; Z['net'] = Z.pnl - cost
    print(f"\n{book} {tf}: {len(Z):,} flips scored")
    tops = {}
    for k in ('BASE', 'HTF', 'TRAVEL', 'BLEND'):
        q = Z.groupby('era')[k].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); top = Z[q == 5]; tops[k] = {pp: g.net.mean() for pp, g in top.groupby('per')}
        nb = [pp for pp in tops[k] if pp not in ('2018', '2022')]
        print(f"   {k:6s} rho {spearmanr(Z[k], Z.run)[0]:+.3f} | top fifth: median run {top.run.median():.1%} | cascade {top.NEXT_casc.mean():.0%} | flip entry {top.net.mean():+.2%} | C2 {(top.C2 - cost).mean():+.2%}"
              + ('' if k == 'BASE' else f" | flip-entry better than BASE in {sum(tops[k][pp] > tops['BASE'].get(pp, -9) for pp in nb)}/{len(nb)} non-bear periods")
              + f" | by period {' '.join(f'{pp} {v:+.2%}' for pp, v in tops[k].items())}")
