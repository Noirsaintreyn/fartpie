"""836b: is the GRU gain on lc 15m / sc 4h stable across training seeds? (same walk-forward as 836)"""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_836_models.py').read(); exec(src[:src.index('def run_book')])
from scipy.stats import spearmanr
R = pickle.load(open('/home/claude/data833/r836.pkl', 'rb'))
for key in [('lc', '15m'), ('sc', '4h')]:
    L, P = R[key]; U = A[(A.book == key[0]) & (A.tf == key[1])]; idx = U.index.values
    Xb_ = X_of(L, BASE + NEW); y = np.log1p(L.run.values); ok = Xb_.notna().all(1).values & np.isfinite(y); Xb_ = X_of(L, BASE); mon = L.t.dt.to_period('M')
    for seed in (1, 2):
        G = np.full(len(L), np.nan)
        for m in sorted(mon.unique()):
            ms = m.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values & ok; tb = (mon == m).values & ok
            if tr.sum() < 150 or not tb.any(): continue
            ti = np.where(tr)[0][np.argsort(L.t.values[tr], kind='stable')]
            G[tb] = net(Xb_.values[ti], y[ti], Xb_.values[tb], SQ[idx[ti]], SQ[idx[tb]], epochs=12, seed=seed)
        Z = L.assign(R=P['R'], G=G, G0=P['M3']).dropna(subset=['R', 'G', 'G0'])
        era = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if key[0] == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
        Z = Z.assign(era=era); q = Z.groupby('era').G.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
        eras = ' '.join(f"{e} {spearmanr(g.G, g.run)[0]:+.2f} (ridge {spearmanr(g.R, g.run)[0]:+.2f})" for e, g in Z.groupby('era') if len(g) >= 30)
        print(f"{key} seed {seed}: GRU rho {spearmanr(Z.G, Z.run)[0]:+.3f} vs ridge {spearmanr(Z.R, Z.run)[0]:+.3f} [{eras}] | top-fifth median {Z.run[q == 5].median():.1%} | avg of seeds 0-{seed} rho {spearmanr((Z.G + Z.G0) / 2, Z.run)[0]:+.3f}", flush=True)
