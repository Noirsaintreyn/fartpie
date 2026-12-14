"""Report 730 (declared in IDEOLOGY.md 730): volatility -> direction screen. Drift-to-noise (trend t-stats, Christoffersen-Diebold probability) and realised
skewness / kurtosis, on the 725 universes with the 725 method. Run from the repo root (needs u725_U*.pkl)."""
import os, sys, glob, numpy as np, pandas as pd, warnings
from scipy.stats import norm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean, bars15
import report_725_jump_screen as R725

NEW = ['TSR20', 'TSR60', 'TSR120', 'CD', 'RSK22', 'RSK60', 'RKU22', 'RSKI5']
R725.FAM.update({k: ('drift/noise' if k.startswith(('TSR', 'CD')) else 'realised skew/kurt') for k in NEW})

def daily(q):
    c = q.close.values.astype(float); r = pd.Series(np.r_[np.nan, np.diff(np.log(c))], index=q.index); lc = pd.Series(np.log(c), index=q.index); out = {}
    sd = r.rolling(60).std()
    for n in (20, 60, 120): out[f'TSR{n}'] = (lc - lc.shift(n)) / (r.rolling(n).std() * np.sqrt(n))
    har = np.sqrt(0.4 * r ** 2 + 0.4 * (r ** 2).rolling(5).mean() + 0.2 * (r ** 2).rolling(22).mean()); out['CD'] = pd.Series(norm.cdf(r.rolling(252).mean() / har), index=q.index)
    for n in (22, 60):
        s3, s2 = (r ** 3).rolling(n).sum(), (r ** 2).rolling(n).sum(); out[f'RSK{n}'] = np.sqrt(n) * s3 / s2 ** 1.5
    out['RKU22'] = 22 * (r ** 4).rolling(22).sum() / (r ** 2).rolling(22).sum() ** 2
    return pd.DataFrame(out)

if __name__ == '__main__':
    RAW = pd.read_pickle(SP + 'daily660.pkl'); U = {lab: pd.read_pickle(SP + f'u725_{lab}.pkl') for lab in ('U1', 'U2', 'U3')}
    names = sorted(set().union(*[set(u.tk) for u in U.values()])); DF = {tk: daily(clean(RAW[tk])) for tk in names if tk in RAW}; print(f"730: daily features for {len(DF)} names", flush=True)
    IB = {}
    for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet')):
        tk = os.path.basename(f).split('_15m_')[0]; H = bars15(f); r = np.log(H.close).diff(); d = H.index.normalize()
        g = pd.DataFrame({'r2': r ** 2, 'r3': r ** 3, 'n': r.notna().astype(float)}).groupby(d).sum(); s = g.rolling(5).sum(); IB[tk] = (np.sqrt(s.n) * s.r3 / s.r2 ** 1.5)
    res = []
    for lab, X in U.items():
        rows = np.full((len(X), len(NEW)), np.nan); X = X.reset_index(drop=True)
        for tk, g in X.groupby('tk'):
            if tk not in DF: continue
            F = DF[tk]; dd = g.t.dt.normalize().values; k = F.index.searchsorted(dd) - 1; ok = k >= 0
            for j, f in enumerate(NEW[:-1]): rows[g.index[ok], j] = F[f].values[k[ok]]
            if tk in IB and lab != 'U1':
                s = IB[tk]; k2 = s.index.searchsorted(dd) - 1; ok2 = k2 >= 0; rows[g.index[ok2], NEW.index('RSKI5')] = s.values[k2[ok2]]
        X[NEW] = rows
        print(f"  {lab}: {len(X)} flips; coverage " + ', '.join(f"{f} {X[f].notna().mean():.0%}" for f in ('TSR60', 'CD', 'RSK22', 'RSKI5')) + ' | Spearman with BV22: ' + ', '.join(f"{f} {X[f].corr(X.BV22, method='spearman'):+.2f}" for f in NEW if X[f].notna().any()), flush=True)
        for f in NEW:
            r = R725.screen(X, f, lab)
            if r: r['rho_bv'] = X[f].corr(X.BV22, method='spearman'); r['verdict'] = 'STRONG' if r['verdict'] != 'fail' and r['t'] >= 2.9 else ('LEAD' if r['verdict'] != 'fail' else 'fail'); res.append(r)
    R = pd.DataFrame(res); print('\nSCREEN (direction from 2019-21; test = 2018 + 2022-26)')
    for r in R.itertuples():
        tag = '' if r.verdict == 'fail' else (' [vol again]' if abs(r.rho_bv) >= .5 else ' [not vol]')
        print(f"  {r.univ} {r.feat:6s} {r.fam:18s} {r.dir:4s} | train {r.train_run:+.1%} | TEST runner {r.test_run:+.1%} (t {r.t:+.1f}) net {r.test_net:+.2%} | eras {r.eras} ({r.pos}) | rho(BV22) {r.rho_bv:+.2f} -> {r.verdict}{tag}")
    R.to_csv('xs/report_730_screen.csv', index=False)
