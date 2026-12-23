"""825: directly forecast the vector flip's own move (RUN = log MFE, CAPTURE = trade return), rolling 12m (IDEOLOGY 825)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
src = open('xs/report_824_big_movers.py').read()
exec(src[:src.index("y = C.entry.dt.year")])                                   # C with PRED (823) and MFE
R23 = pd.read_pickle('/home/claude/data808/r823.pkl')
import glob
from report_707_learner_largecap import bars15
# HAR RV features again (823 computed them inline): rebuild quickly
C['RVd'] = np.nan; C['RVw'] = np.nan; C['RVm'] = np.nan
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx): continue
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]
    lr = np.log(H.close).diff(); dRV = (lr ** 2).groupby(H.index.normalize()).sum(); dRV = dRV[dRV > 0]
    har = pd.DataFrame(dict(d=dRV, w=dRV.rolling(5).mean(), m=dRV.rolling(22).mean())).shift(1)
    dd = C.entry[idx].dt.normalize().values; hv = har.reindex(dd)
    C.loc[idx, ['RVd', 'RVw', 'RVm']] = hv[['d', 'w', 'm']].values
LOGF = ['ATRP15', 'DATRP', 'RVd', 'RVw', 'RVm', 'SPYRV', 'RVOL15', 'RATIO']; LINF = ['PUSH15', 'STR15', 'BULL1H', 'DBULL', 'WBULL', 'RS5', 'D20', 'D50', 'D200', 'TOD']
X = pd.concat([np.log(C[LOGF].clip(lower=1e-8)), C[LINF], C.h1.astype(float).rename('h1')], axis=1)
C['T_RUN'] = np.log(C.MFE.clip(lower=1e-4)); C['T_CAP'] = C.ret; C['month'] = C.entry.dt.to_period('M')
for tg in ('T_RUN', 'T_CAP'):
    C['P' + tg] = np.nan
    for m in sorted(C.month.unique()):
        ms = m.to_timestamp(); tr = (C.exit < ms) & (C.entry >= ms - pd.DateOffset(months=12)) & C[tg].notna() & X.notna().all(axis=1); te = (C.month == m) & X.notna().all(axis=1)
        if tr.sum() < 500 or not te.any(): continue
        mu, sd = X[tr].mean(), X[tr].std().replace(0, 1); A = np.c_[np.ones(tr.sum()), ((X[tr] - mu) / sd).values]
        yv = C.loc[tr, tg].values
        if tg == 'T_CAP': yv = np.clip(yv, *np.quantile(yv, [.01, .99]))     # winsorise returns for the fit
        beta = np.linalg.solve(A.T @ A + 1.0 * np.eye(A.shape[1]), A.T @ yv)  # light ridge
        C.loc[te, 'P' + tg] = np.c_[np.ones(te.sum()), ((X[te] - mu) / sd).values] @ beta
ER = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)); Z = C.dropna(subset=['PT_RUN', 'PT_CAP', 'MFE'])
sp = lambda a, b, m=None: spearmanr(Z[a] if m is None else Z[a][m], Z[b] if m is None else Z[b][m])[0]
print(f"flips with both forecasts: {len(Z):,}")
for nm, p, t in (('RUN model -> run (MFE)', 'PT_RUN', 'MFE'), ('RUN model -> capture (ret)', 'PT_RUN', 'ret'), ('CAPTURE model -> capture', 'PT_CAP', 'ret'), ('CAPTURE model -> run', 'PT_CAP', 'MFE'),
                 ('823 stock-vol model -> run', 'PRED', 'MFE'), ('ratio -> capture', 'RATIO', 'ret')):
    print(f"  {nm:30s} all {sp(p, t):+.3f} | " + ' '.join(f"{e} {sp(p, t, Z.entry.dt.year.between(a, b)):+.3f}" for e, a, b in ER))
Z['qc'] = Z.groupby(Z.entry.dt.year).PT_CAP.transform(lambda s: pd.qcut(s, 5, labels=False) + 1); Z['qr'] = Z.groupby(Z.entry.dt.year).PT_RUN.transform(lambda s: pd.qcut(s, 5, labels=False) + 1)
print('  by predicted CAPTURE fifth: ' + ' | '.join(f"Q{k} ret {g.ret.mean():+.2%} run {g.MFE.median():.2%}" for k, g in Z.groupby('qc')))
print('  by predicted RUN fifth:     ' + ' | '.join(f"Q{k} ret {g.ret.mean():+.2%} run {g.MFE.median():.2%}" for k, g in Z.groupby('qr')))
s24 = open('xs/report_824_big_movers.py').read(); blk = s24[s24.index("bd = pd.bdate_range"):s24.index("base, nb = book()")]
blk = blk.replace("C['P_PRED'] = trail_pct('PRED'); C['P_RATIO'] = trail_pct('RATIO')", "")
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
exec(blk)
C['P_CAP'] = trail_pct('PT_CAP')
base, nb = book(); print('\nBOOKS'); print(fmt('BASE (ratio order)', base, nb))
for nm, kw in (('C1 biggest predicted run first', dict(key=C.PT_RUN)), ('C2 biggest predicted capture first', dict(key=C.PT_CAP)), ('C3 ratio order, skip bottom capture', dict(skip=(C.P_CAP < .2).values))):
    r, n = book(**kw); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
