"""834b: large-cap live port vs 828 M0 on the SAME flips (the book's f782 candidates)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
A = pd.read_pickle('/home/claude/data833/flips834.pkl'); A = A[A.book == 'lc'].reset_index(drop=True)
def oos(L, months=12, minn=150):
    P = pd.Series(np.nan, index=L.index); mon = L.t.dt.to_period('M'); X = EM._X(L); ok = X.notna().all(axis=1)
    for m in sorted(mon.unique()):
        mdl = EM.fit(L, m.to_timestamp(), months, minn); te = (mon == m) & ok
        if mdl and te.any(): P[te] = np.c_[np.ones(te.sum()), (X[te].values - np.array(mdl['mu'])) / np.array(mdl['sd'])] @ np.array(mdl['beta'])
    return P
A['P'] = np.nan
for tf, g in A.groupby('tf'): A.loc[g.index, 'P'] = oos(g.reset_index(drop=True)).values
A['end'] = pd.to_datetime(A.t) + pd.to_timedelta(np.where(A.tf == '1h', 60, 15), unit='m'); A['end'] = A['end'].astype('datetime64[ns]'); C_ = None
C = pd.read_pickle('/home/claude/data772/f782.pkl'); R = pickle.load(open('/home/claude/data808/r828.pkl', 'rb')); C['M0'] = R['M0 12m monthly'].values
C['tf'] = np.where(C.h1, '1h', '15m'); C['entry'] = pd.to_datetime(C.entry).astype('datetime64[ns]')
src = open('xs/report_826_flip_lookback.py').read()
M = []
for (tk, tf), g in C.groupby(['tk', 'tf']):
    a = A[(A.tk == tk) & (A.tf == tf)].sort_values('end')
    if not len(a): continue
    m = pd.merge_asof(g.sort_values('entry'), a[['end', 'P', 'run', 'exit']].rename(columns={'exit': 'pexit'}), left_on='entry', right_on='end', direction='backward', tolerance=pd.Timedelta('18h'))
    M.append(m)
M = pd.concat(M); M = M.dropna(subset=['P', 'M0'])
print(f"matched {len(M):,} of {len(C):,} f782 candidates")
for nm, g in [('all', M)] + list(M.groupby(np.select([M.entry.dt.year <= 2021, M.entry.dt.year <= 2023], ['19-21', '22-23'], '24-26'))):
    print(f"  {nm}: n {len(g):,} | port rho vs run {spearmanr(g.P, g.run)[0]:+.2f} | M0 rho vs run {spearmanr(g.M0, g.run)[0]:+.2f} | port-M0 corr {spearmanr(g.P, g.M0)[0]:+.2f}")
for nm, col in (('port', 'P'), ('M0', 'M0')):
    q = M.groupby(M.entry.dt.year)[col].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    print(f"  {nm}: median run top fifth {M.run[q == 5].median():.1%} vs bottom {M.run[q == 1].median():.1%} | +2% {(M.run[q == 5] >= .02).mean():.0%} vs {(M.run[q == 1] >= .02).mean():.0%}")
