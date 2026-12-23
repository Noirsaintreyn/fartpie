"""837 D: does the expected-move model add shorts? Ridge on BEAR flips (IDEOLOGY 837 D)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']
def X_of(L):
    X = L[EM.FEAT].astype(float).copy()
    for f in EM.LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan)
def oos(L, w):
    X = X_of(L).values; y = np.log1p(L.run.values); ok = np.isfinite(X).all(1) & np.isfinite(y); P = np.full(len(L), np.nan); mon = L.t.dt.to_period('M')
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=w))).values & ok; tb = (mon == mo).values & ok
        if tr.sum() < 150 or not tb.any(): continue
        a, b = X[tr], X[tb]; mu, sd = a.mean(0), a.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(a)), (a - mu) / sd]
        beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr]); P[tb] = np.c_[np.ones(tb.sum()), (b - mu) / sd] @ beta
    return P
for (book, tf), L in A[A.side == -1].groupby(['book', 'tf']):
    L = L.reset_index(drop=True); cost = .0002 if book == 'lc' else .002; L['net'] = L.pnl - cost; big = .02 if book == 'lc' else .2
    L['era'] = np.select([L.t.dt.year <= 2021, L.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else L.t.dt.year.astype(str) + np.where(L.t.dt.month <= 6, 'H1', 'H2')
    print(f"\n{book} {tf} BEAR flips: {len(L):,}")
    for w in (6, 12, 24):
        L['P'] = oos(L, w); Z = L.dropna(subset=['P']).copy(); Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
        top, bot = Z[Z.q == 5], Z[Z.q == 1]
        eras = ' '.join(f"{e} {spearmanr(g.P, g.run)[0]:+.2f}" for e, g in Z.groupby('era') if len(g) >= 30)
        print(f"  {w:2d}m: scored {len(Z):,} | rho {spearmanr(Z.P, Z.run)[0]:+.3f} [{eras}] | median drop top fifth {top.run.median():.1%} vs bottom {bot.run.median():.1%} | reach -{big:.0%}: {(top.run >= big).mean():.0%} vs {(bot.run >= big).mean():.0%}")
        if w == 12:
            for nm, g in (('top fifth', top), ('all bear flips', Z), ('bottom fifth', bot)):
                ers = ' '.join(f"{e} {x.net.mean():+.2%} ({(x.net > 0).mean():.0%} win, n {len(x)})" for e, x in g.groupby('era'))
                print(f"       short P&L to the vector exit, after costs, {nm:14s}: mean {g.net.mean():+.2%} median {g.net.median():+.2%} | {ers}")
