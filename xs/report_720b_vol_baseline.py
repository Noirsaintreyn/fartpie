"""Report 720b (declared in IDEOLOGY.md 720b): is the 720 forest more than a volatility filter? 15m / 1h, FROZEN forest vs ATRP-top-20% and HAR-RV22-top-20%. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_720_forest_runners import build, FEATS, RF, OWN
from report_718_intraday_learner import mstats, day_cut, book
from sklearn.ensemble import RandomForestClassifier

if __name__ == '__main__':
    A = build(); trn = A.y_.between(2019, 2021) & (A.exit < '2022-01-01')
    for k in OWN[:-1] + ['IVS', 'IVRV']: A[k] = A[k].astype(float).clip(-10, 10).fillna(0)
    X = A[FEATS].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); A[FEATS] = X.fillna(X[trn].median())
    for tf in ('15m', '1h'):
        T = A[A.tf == tf].sort_values('t').reset_index(drop=True); tr = T.y_.between(2019, 2021) & (T.exit < '2022-01-01'); thr = T[tr].net.quantile(.9); T['RUN'] = (T.net >= thr).astype(int)
        T['FOREST'] = RandomForestClassifier(**RF).fit(T.loc[tr, FEATS], T.loc[tr, 'RUN']).predict_proba(T[FEATS])[:, 1]; T['ATRP_TOP'] = T.ATRP; T['HRV_TOP'] = T.HRV22
        M = ['FOREST', 'ATRP_TOP', 'HRV_TOP']
        for c in M: T[c + '_c'] = day_cut(T, c)
        S = T[T[[c + '_c' for c in M]].notna().all(axis=1) & ~T.y_.between(2019, 2021)].copy(); bdays = pd.bdate_range(S.t.min().normalize(), S.exit.max().normalize())
        print(f"\n720b {tf} LONG, test years 2018 + 2022-26: {len(S)} flips; corr(FOREST, ATRP) {S.FOREST.corr(S.ATRP, method='spearman'):+.2f}, corr(FOREST, HRV22) {S.FOREST.corr(S.HRV22, method='spearman'):+.2f}")
        rall, _ = book(S, 'FOREST', bdays, np.random.default_rng(1)); ca = mstats(rall.values); print(f"  ALL flips: CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%}")
        R = {}
        for c in M:
            top = S[c] >= S[c + '_c']
            caps = ' / '.join(f"{n} {top[S.y_.between(a, b) & (S.RUN == 1)].mean():.0%}" for n, (a, b) in (('2018', (2018, 2018)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026))))
            r, ntr = book(S[top], c, bdays); R[c] = r; cs = mstats(r.values)
            eras = ' '.join(f"{n} {mstats(r[(r.index.year >= a) & (r.index.year <= b)].values)[1]:+.1%}" for n, (a, b) in (('2018', (2018, 2018)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026))))
            print(f"  {c:8s} runner capture {caps} | top20 mean {S[top].net.mean():+.2%} vs all {S.net.mean():+.2%} | book trades {ntr} CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%} | {eras}")
        mon = bdays.to_period('M'); blocks = [np.where(mon == q)[0] for q in mon.unique()]; g = np.random.default_rng(7); out = []
        for _ in range(3000):
            ix = np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]); out.append([mstats(R[c].values[ix])[0] for c in M])
        O = pd.DataFrame(out, columns=M)
        for c in ('ATRP_TOP', 'HRV_TOP'):
            d = O.FOREST - O[c]; print(f"  FOREST minus {c} Sharpe: median {d.median():+.2f}, 90% [{d.quantile(.05):+.2f}, {d.quantile(.95):+.2f}], P(forest better) {np.mean(d > 0):.0%}")
