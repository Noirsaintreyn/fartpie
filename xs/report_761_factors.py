"""Report 761 (IDEOLOGY 761): factor exposures of the books + cross-sectional momentum regime. Declared before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive, yclose
from report_757_macro_intensity import prior
ERAS = [('19-21', '2019-01-01', '2021-12-31'), ('22-23', '2022-01-01', '2023-12-31'), ('24-26', '2024-01-01', '2026-12-31')]
def px(t): s = yclose(t); s.index = naive(s.index).normalize(); return s[~s.index.duplicated()]
if __name__ == '__main__':
    P = {t: px(t) for t in ('SPY', 'IWM', 'IWD', 'IWF', 'MTUM', 'QUAL', 'USMV')}; r = pd.DataFrame({t: s.pct_change() for t, s in P.items()})
    Fc = pd.DataFrame({'MKT': r.SPY, 'SIZE': r.IWM - r.SPY, 'VALUE': r.IWD - r.IWF, 'MOM': r.MTUM - r.SPY, 'QUAL': r.QUAL - r.SPY, 'LOWVOL': r.USMV - r.SPY}).dropna()
    X7 = pd.read_pickle(SP + 'r757.pkl'); books = {'LIVE': X7['RL']['LIVE'], 'HIGHPROB': X7['RH']['HP']}
    print('761 A: daily book return on ETF factors (OLS; t in brackets; alpha annualised)')
    for nm, b in books.items():
        b = b.copy(); b.index = pd.DatetimeIndex(b.index).normalize()
        for en, a, z in [('all', '2018-01-01', '2026-12-31')] + ERAS:
            D = pd.concat([b.rename('y'), Fc], axis=1, join='inner').loc[a:z].dropna(); D = D[D.y != 0] if nm == 'HIGHPROB' and False else D
            if len(D) < 120: continue
            Xm = np.c_[np.ones(len(D)), D[Fc.columns].values]; beta, *_ = np.linalg.lstsq(Xm, D.y.values, rcond=None); res = D.y.values - Xm @ beta
            s2 = res @ res / (len(D) - Xm.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(Xm.T @ Xm))); r2 = 1 - res.var() / D.y.var()
            print(f"  {nm:8s} {en:5s} n {len(D)} R2 {r2:.2f} alpha {beta[0] * 252:+.1%}/yr [{beta[0] / se[0]:+.1f}] | " + ' '.join(f"{c} {beta[i + 1]:+.2f} [{beta[i + 1] / se[i + 1]:+.1f}]" for i, c in enumerate(Fc.columns)))
    # ---- B: momentum regime reads
    RAW = pd.read_pickle(SP + 'daily660.pkl'); names = sorted(set(pd.read_pickle(SP + 'e705.pkl').tk))
    C = {}
    for tk in names:
        if tk in RAW:
            q = clean(RAW[tk]).close; q.index = naive(q.index).normalize(); C[tk] = q[~q.index.duplicated()]
    C = pd.DataFrame(C).sort_index(); C = C[C.index >= '2016-01-01']; me = C.groupby(C.index.to_period('M')).tail(1).index
    rets = C.pct_change(); ls = pd.Series(0.0, index=C.index)
    for i in range(13, len(me) - 1):
        d0 = me[i]; sig = C.loc[me[i - 1]] / C.loc[me[i - 12]] - 1; sig = sig.dropna()
        if len(sig) < 100: continue
        top, bot = sig[sig >= sig.quantile(.9)].index, sig[sig <= sig.quantile(.1)].index
        per = rets.loc[(rets.index > d0) & (rets.index <= me[i + 1])]; ls.loc[per.index] = per[top].mean(axis=1) - per[bot].mean(axis=1)
    lsc = (1 + ls).cumprod(); mt = (P['MTUM'] / P['SPY']).reindex(C.index).ffill()
    R = pd.DataFrame(index=C.index); R['MOMREG'] = (mt / mt.shift(63) - 1 > 0).astype(float).where(mt.shift(63).notna()); R['MOMLS'] = (lsc / lsc.shift(63) - 1 > 0).astype(float).where(lsc.index >= '2017-06-01')
    print(f"\n761 B: share of days momentum paying 2018-26: MOMREG {R.MOMREG['2018':].mean():.0%}, MOMLS {R.MOMLS['2018':].mean():.0%}; agreement {(R.MOMREG == R.MOMLS)['2018':].mean():.0%}; latest {R.index[-1].date()} MOMREG {R.MOMREG.iloc[-1]:.0f} MOMLS {R.MOMLS.iloc[-1]:.0f}")
    T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
    order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
    for j in order:
        e = S.entry.values[j]; op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(S.exit.values[j]); took[j] = True
    S = pd.concat([S, prior(R, S.entry.values)], axis=1)[took]; ys = S.entry.dt.year
    B0 = pd.read_pickle(SP + 'r755d.pkl')['B0'].reset_index(drop=True); B0 = pd.concat([B0, prior(R, B0.t.values)], axis=1); yh = pd.DatetimeIndex(B0.t).year
    for k in ('MOMREG', 'MOMLS'):
        dl, dh = [], []
        print(f"\n=== {k} (favourable = momentum paying) ===")
        for en, a, b_ in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
            e = (ys >= a) & (ys <= b_); x1, x0 = S[e & (S[k] == 1)].ret, S[e & (S[k] == 0)].ret; dl.append(x1.mean() - x0.mean())
            print(f"  LIVE taken {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
        for en, a, b_ in (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
            e = (yh >= a) & (yh <= b_); x1, x0 = B0[e & (B0[k] == 1)].net, B0[e & (B0[k] == 0)].net; dh.append(x1.mean() - x0.mean())
            print(f"  HP picks  {en}: favourable {x1.mean():+.2%} (n {len(x1)}) vs other {x0.mean():+.2%} (n {len(x0)}) -> {x1.mean() - x0.mean():+.2%}")
        print(f"  USEFUL: LIVE {'YES' if all(d > 0 for d in dl if d == d) else 'no'} | HP {'YES' if all(d > 0 for d in dh if d == d) else 'no'}")
