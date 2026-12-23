"""826: per-stock flip-time HAR lookback forecasts of run and capture (IDEOLOGY 826)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
src = open('xs/report_824_big_movers.py').read(); exec(src[:src.index("y = C.entry.dt.year")])        # C with MFE
s24 = src[src.index("bd = pd.bdate_range"):src.index("base, nb = book()")].replace("C['P_PRED'] = trail_pct('PRED'); C['P_RATIO'] = trail_pct('RATIO')", "")
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
exec(s24)
C['RUN'] = np.log(C.MFE.clip(lower=1e-4)); C['CAP'] = C.ret
for tg in ('RUN', 'CAP'):
    for k in (1, 5, 20): C[f'{tg}_L{k}'] = np.nan
for (tk, h1), g in C.groupby(['tk', 'h1']):
    ex = g.sort_values('exit'); xt = ex.exit.values
    for i, e in zip(g.index, g.entry.values):
        n = np.searchsorted(xt, e, 'right')                          # flips of this name/track that exited before this entry
        if n == 0: continue
        prev = ex.iloc[:n]
        for tg in ('RUN', 'CAP'):
            v = prev[tg].dropna().values
            if not len(v): continue
            C.at[i, f'{tg}_L1'] = v[-1]; C.at[i, f'{tg}_L5'] = v[-5:].mean(); C.at[i, f'{tg}_L20'] = v[-20:].mean()
C['month'] = C.entry.dt.to_period('M')
for tg in ('RUN', 'CAP'):
    F = [f'{tg}_L1', f'{tg}_L5', f'{tg}_L20']; C['H_' + tg] = np.nan
    for m in sorted(C.month.unique()):
        ms = m.to_timestamp(); tr = (C.exit < ms) & (C.entry >= ms - pd.DateOffset(months=12)) & C[F + [tg]].notna().all(axis=1); te = (C.month == m) & C[F].notna().all(axis=1)
        if tr.sum() < 500 or not te.any(): continue
        yv = C.loc[tr, tg].values; yv = np.clip(yv, *np.quantile(yv, [.01, .99]))
        A = np.c_[np.ones(tr.sum()), C.loc[tr, F].values]; beta = np.linalg.lstsq(A, yv, rcond=None)[0]; C.loc[te, 'H_' + tg] = np.c_[np.ones(te.sum()), C.loc[te, F].values] @ beta
ER = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
print(f"flips with a 20-flip lookback: {C.RUN_L20.notna().mean():.0%}; with HAR-F run {C.H_RUN.notna().mean():.0%}, capture {C.H_CAP.notna().mean():.0%}")
for p, t in (('RUN_L1', 'MFE'), ('RUN_L5', 'MFE'), ('RUN_L20', 'MFE'), ('H_RUN', 'MFE'), ('H_RUN', 'ret'), ('CAP_L1', 'ret'), ('CAP_L5', 'ret'), ('CAP_L20', 'ret'), ('H_CAP', 'ret')):
    Z = C.dropna(subset=[p, t]); print(f"  {p:8s} -> {'run' if t == 'MFE' else 'capture':7s} all {spearmanr(Z[p], Z[t])[0]:+.3f} | " + ' '.join(f"{e} {spearmanr(Z[p][Z.entry.dt.year.between(a, b)], Z[t][Z.entry.dt.year.between(a, b)])[0]:+.3f}" for e, a, b in ER))
for p in ('H_RUN', 'H_CAP', 'CAP_L20'):
    Z = C.dropna(subset=[p]).copy(); Z['q'] = Z.groupby(Z.entry.dt.year)[p].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    print(f"  by {p} fifth: " + ' | '.join(f"Q{k} ret {g.ret.mean():+.2%} run {g.MFE.median():.2%}" for k, g in Z.groupby('q')))
C['P_L20C'] = trail_pct('CAP_L20')
base, nb = book(); print('\nBOOKS'); print(fmt('BASE (ratio order)', base, nb))
for nm, kw in (('D1 HAR-F run order', dict(key=C.H_RUN)), ('D2 HAR-F capture order', dict(key=C.H_CAP)), ('D3 ratio, skip bottom L20 capture', dict(skip=(C.P_L20C < .2).values))):
    r, n = book(**kw); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
