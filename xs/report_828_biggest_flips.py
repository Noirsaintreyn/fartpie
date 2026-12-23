"""828: identify the biggest-moving flips (run = MFE to the vector exit) - fast and regime-spliced forecasts (IDEOLOGY 828)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
src = open('xs/report_826_flip_lookback.py').read(); exec(src[:src.index("C['month'] = C.entry.dt.to_period('M')")])   # C with MFE, RUN, RUN_L1/L5/L20
s25 = open('xs/report_825_flip_move.py').read(); exec(s25[s25.index("C['RVd'] = np.nan"):s25.index("LOGF = ")])                        # HAR RV features
LOGF = ['ATRP15', 'DATRP', 'RVd', 'RVw', 'RVm', 'SPYRV', 'RVOL15', 'RATIO']; LINF = ['PUSH15', 'STR15', 'BULL1H', 'DBULL', 'WBULL', 'RS5', 'D20', 'D50', 'D200', 'TOD', 'MKT', 'VIXREL']
XB = pd.concat([np.log(C[LOGF].clip(lower=1e-8)), C[LINF], C.h1.astype(float).rename('h1')], axis=1)
XL = pd.concat([XB, C[['RUN_L1', 'RUN_L5', 'RUN_L20']]], axis=1)
y = C.RUN.values; ex_order = np.argsort(C.exit.values, kind='stable'); xt = C.exit.values[ex_order]
C['MACRO'] = C.MKT.astype(int).astype(str) + C.VIXREL.astype(int).astype(str); C['FLIP'] = np.where(C.h1, '1h', '15m') + np.where(np.where(C.h1, C.DBULL, C.BULL1H) == 1, '+', '-')
C['DOW'] = C.entry.dt.dayofweek.astype(str); C['COMBO'] = C.MACRO + C.FLIP
def ridge(A, yy, B, lam=10):
    mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; A = np.c_[np.ones(len(A)), (A - mu) / sd]; beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ yy)
    return np.c_[np.ones(len(B)), (B - mu) / sd] @ beta
def fast(X, N, cell=None):
    Xv = X.values; ok = np.isfinite(Xv).all(1) & np.isfinite(y); out = np.full(len(C), np.nan)
    for d, g in C.groupby(C.entry.dt.normalize()):
        n = np.searchsorted(xt, np.datetime64(d), 'left'); past = ex_order[:n]; past = past[ok[past]]
        gi = g.index[ok[g.index] | np.isfinite(Xv[g.index]).all(1)]; gi = gi[np.isfinite(Xv[gi]).all(1)]
        if not len(gi): continue
        if cell is None:
            tr = past[-N:]
            if len(tr) >= min(N, 300): out[gi] = ridge(Xv[tr], y[tr], Xv[gi])
        else:
            cv = C[cell].values
            for c_, gg in pd.Series(gi, index=cv[gi]).groupby(level=0):
                tr = past[cv[past] == c_][-N:]
                if len(tr) >= min(N, 150): out[gg.values] = ridge(Xv[tr], y[tr], Xv[gg.values])
    return pd.Series(out, index=C.index)
def m0():
    out = np.full(len(C), np.nan); Xv = XB.values; ok = np.isfinite(Xv).all(1) & np.isfinite(y); mon = C.entry.dt.to_period('M')
    for m in sorted(mon.unique()):
        ms = m.to_timestamp(); tr = np.where((C.exit < ms).values & (C.entry >= ms - pd.DateOffset(months=12)).values & ok)[0]; te = np.where((mon == m).values & np.isfinite(Xv).all(1))[0]
        if len(tr) >= 500 and len(te): out[te] = ridge(Xv[tr], y[tr], Xv[te], lam=1)
    return pd.Series(out, index=C.index)
M = {'M0 12m monthly': m0()}
for N in (300, 600, 1200): M[f'M1 last {N}, daily'] = fast(XB, N)
for cell, N in (('MACRO', 600), ('FLIP', 600), ('DOW', 600), ('COMBO', 300)): M[f'M2 {cell} cell, last {N}'] = fast(XB, N, cell)
M['M3 last 600 + own-flip lookback'] = fast(XL, 600)
ER = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
C['big'] = C.groupby(C.entry.dt.year).MFE.transform(lambda s: s >= s.quantile(.9))
common = np.logical_and.reduce([M[k].notna().values for k in M]) & C.MFE.notna().values; print(f"flips scored by every model: {common.sum():,} of {len(C):,}")
print(f"{'model':34s} | Spearman 19-21 / 22-23 / 24-26 | top-fifth catch of top-10% runs | median run top vs bottom fifth")
for k, s in M.items():
    Z = C[common].assign(p=s[common]); Z['q'] = Z.groupby(Z.entry.dt.year).p.transform(lambda v: pd.qcut(v.rank(method='first'), 5, labels=False) + 1)
    rho = [spearmanr(Z.p[Z.entry.dt.year.between(a, b)], Z.RUN[Z.entry.dt.year.between(a, b)])[0] for _, a, b in ER]
    catch = [Z[Z.big & Z.entry.dt.year.between(a, b)].q.eq(5).mean() for _, a, b in ER]
    print(f"{k:34s} | {rho[0]:+.3f} / {rho[1]:+.3f} / {rho[2]:+.3f} | {catch[0]:.0%} / {catch[1]:.0%} / {catch[2]:.0%} | {Z[Z.q == 5].MFE.median():.2%} vs {Z[Z.q == 1].MFE.median():.2%}")
pd.to_pickle({k: v for k, v in M.items()}, '/home/claude/data808/r828.pkl')
