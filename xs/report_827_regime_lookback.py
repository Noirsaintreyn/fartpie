"""827: fast regime-spliced lookback forecasts of flip capture (IDEOLOGY 827)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
src = open('xs/report_824_big_movers.py').read(); exec(src[:src.index("C['MFE'] = np.nan")])
s24 = src[src.index("bd = pd.bdate_range"):src.index("base, nb = book()")].replace("C['P_PRED'] = trail_pct('PRED'); C['P_RATIO'] = trail_pct('RATIO')", "")
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
exec(s24)
C['capc'] = C.ret.clip(-.10, .10)
C['MACRO'] = C.MKT.astype(int).astype(str) + C.VIXREL.astype(int).astype(str)
C['FLIP'] = np.where(C.h1, '1h', '15m') + np.where(np.where(C.h1, C.DBULL, C.BULL1H) == 1, '+', '-')
C['DOW'] = C.entry.dt.dayofweek.astype(str); C['COMBO'] = C.MACRO + C.FLIP
def cell_fc(col, K):
    out = np.full(len(C), np.nan)
    for _, g in C.groupby(col):
        ex = g.sort_values('exit'); xt = ex.exit.values; cs = np.r_[0, np.cumsum(ex.capc.values)]
        n = np.searchsorted(xt, g.entry.values, 'right'); k = np.minimum(n, K); ok = k >= min(K, 50)
        out[g.index[ok]] = (cs[n[ok]] - cs[n[ok] - k[ok]]) / k[ok]
    return pd.Series(out, index=C.index)
ER = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
def ev(nm, s):
    Z = C.assign(p=s).dropna(subset=['p']); return f"  {nm:22s} cov {len(Z) / len(C):.0%} | rho all {spearmanr(Z.p, Z.ret)[0]:+.3f} | " + ' '.join(f"{e} {spearmanr(Z.p[Z.entry.dt.year.between(a, b)], Z.ret[Z.entry.dt.year.between(a, b)])[0]:+.3f}" for e, a, b in ER)
FC = {}
print('FORECAST vs CAPTURE (Spearman):')
for col in ('MACRO', 'FLIP', 'DOW', 'COMBO'):
    for K in ((150, 300, 600) if col != 'COMBO' else (150, 75, 300)):
        s = cell_fc(col, K); FC[(col, K)] = s; print(ev(f"{col} K{K}", s))
# FAST ridge on the last 300 exited flips, refit daily
LOGF = ['ATRP15', 'DATRP', 'SPYRV', 'RVOL15', 'RATIO']; LINF = ['PUSH15', 'STR15', 'BULL1H', 'DBULL', 'WBULL', 'RS5', 'D20', 'D50', 'D200', 'TOD', 'MKT', 'VIXREL']
X = pd.concat([np.log(C[LOGF].clip(lower=1e-8)), C[LINF], C.h1.astype(float).rename('h1')], axis=1).values; yv = C.capc.values
ox = np.argsort(C.exit.values, kind='stable'); xt = C.exit.values[ox]; FR = np.full(len(C), np.nan)
for d, g in C.groupby(C.entry.dt.normalize()):
    n = np.searchsorted(xt, np.datetime64(d), 'left')
    if n < 300: continue
    tr = ox[n - 300:n]; A = X[tr]; mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; A = (A - mu) / sd; A = np.c_[np.ones(len(A)), A]
    beta = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ yv[tr]); B = np.c_[np.ones(len(g)), (X[g.index] - mu) / sd]; FR[g.index] = B @ beta
C['FR'] = FR; print(ev('FAST-RIDGE (300)', C.FR))
for col in ('MACRO', 'FLIP', 'DOW', 'COMBO'):
    s = FC[(col, 300 if col != 'COMBO' else 150)]; Z = C.assign(p=s).dropna(subset=['p'])
    print(f"  {col}: flips whose cell's recent mean < 0: {(Z.p < 0).mean():.0%}, their capture {Z.ret[Z.p < 0].mean():+.2%} vs {Z.ret[Z.p >= 0].mean():+.2%}")
base, nb = book(); print('\nBOOKS'); print(fmt('BASE (ratio order)', base, nb))
for col in ('MACRO', 'FLIP', 'DOW', 'COMBO'):
    s = FC[(col, 300 if col != 'COMBO' else 150)]
    for nm, kw in ((f'U1 {col} cell first', dict(key=s.fillna(s.median()) * 1e4 + C.RATIO.rank(pct=True))), (f'U2 {col} skip cold cells', dict(skip=(s < 0).values))):
        r, n = book(**kw); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
r, n = book(key=C.FR); ok, ne, p = verdict(r, base, bd); print(fmt('F1 FAST-RIDGE order', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
print('\ninfo - U2 skip cold cells at other K:')
for col in ('MACRO', 'FLIP', 'DOW'):
    for K in (150, 600):
        r, n = book(skip=(FC[(col, K)] < 0).values); c = mstats(r); print(f"  {col} K{K}: CAGR {c[1]:+.1%} Sh {c[0]:.2f} DD {c[2]:.1%}")
