"""849: last-N-flips lookback vs 12m; the flip as a two-barrier race (IDEOLOGY 849)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; A = A[A.side == 1]
C = pd.read_pickle('/home/claude/data833/r842.pkl')[['book', 'tf', 'tk', 't', 'C2 +0.5 ATR']].rename(columns={'C2 +0.5 ATR': 'C2'})
def oos(L, mode):
    X = EM._X(L).values; y = np.log1p(L.run.values); ok = np.isfinite(X).all(1) & np.isfinite(y); P = np.full(len(L), np.nan); mon = L.t.dt.to_period('M')
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tb = (mon == mo).values & ok
        ex = (L.exit < ms).values & ok
        if mode == '12m': tr = ex & (L.t >= ms - pd.DateOffset(months=12)).values
        else:
            idx = np.where(ex)[0]; idx = idx[np.argsort(L.exit.values[idx], kind='stable')][-mode:]; tr = np.zeros(len(L), bool); tr[idx] = True
        if tr.sum() < 150 or not tb.any(): continue
        a, b = X[tr], X[tb]; mu, sd = a.mean(0), a.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(a)), (a - mu) / sd]
        P[tb] = np.c_[np.ones(tb.sum()), (b - mu) / sd] @ np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr])
    return P
print('A LOOKBACK (top fifth by each model)')
for (book, tf), L in A.groupby(['book', 'tf']):
    L = L.reset_index(drop=True).merge(C[(C.book == book) & (C.tf == tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left'); cost = .0002 if book == 'lc' else .002
    L['era'] = np.select([L.t.dt.year <= 2021, L.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else L.t.dt.year.astype(str) + np.where(L.t.dt.month <= 6, 'H1', 'H2')
    L['per'] = L.t.dt.year.astype(str) if book == 'lc' else L.era; res = {}
    for mode in ('12m', 300, 1000, 3000):
        Z = L.assign(P=oos(L, mode)).dropna(subset=['P']); Z = Z[Z.t >= '2019-01-01'] if book == 'lc' else Z[Z.t >= '2025-01-01']
        q = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); top = Z[q == 5]
        res[mode] = {pp: (g.C2 - cost).mean() for pp, g in top.groupby('per')}
        nb = [pp for pp in res[mode] if pp not in ('2018', '2022')]
        print(f"   {book} {tf} {str(mode):>5}: scored {len(Z):,} | rho {spearmanr(Z.P, Z.run)[0]:+.3f} | top-fifth median run {top.run.median():.1%} | top-fifth C2 mean {(top.C2 - cost).mean():+.2%}"
              + ('' if mode == '12m' else f" | better than 12m in {sum(res[mode][pp] > res['12m'].get(pp, -9) for pp in nb)}/{len(nb)} non-bear periods"))
print('\nB TWO-BARRIER RACE (top-fifth by the live 12m ridge; W = forecast run, L = entry - vector stop)')
R = pd.read_pickle('/home/claude/data833/r841.pkl')
for (book, tf), Z in R.groupby(['book', 'tf']):
    Z = Z.copy(); cost = .0002 if book == 'lc' else .002
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    Z = Z[(Z.risk > 0) & (Z.fc > 0)]; Z['p0'] = Z.risk / (Z.fc + Z.risk); Z['hit'] = Z.run >= Z.fc
    print(f"  {book} {tf}:")
    for qq, g in Z.groupby('q'):
        p, p0 = g.hit.mean(), g.p0.mean(); W, Lr = g.fc.median(), g.risk.median(); ev = p * W - (1 - p) * Lr
        print(f"     fifth {qq}: W {W:.1%} L {Lr:.1%} | random walk p0 {p0:.0%} vs actual {p:.0%} | edge (p - p0)(W + L) {(p - p0) * (W + Lr):+.2%} | EV p W - (1-p) L {ev:+.2%}"
              f" | actual mean at the vector exit {(g.ret - cost).mean():+.2%} | Kelly f {p / Lr - (1 - p) / W:+.1f}x of capital per 100% risk")
