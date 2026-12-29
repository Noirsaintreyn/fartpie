"""911 part B: rolling logistic ladder (state model vs volatility-only vs base rate), per-flip target k*. Run: python3 -I xs/report_911b_ladder.py"""
import numpy as np, pandas as pd, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
F = pd.read_pickle('/home/claude/data911/feat911.pkl').sort_values('te').reset_index(drop=True); K = [0.5, 1.0, 1.5, 2.0, 3.0]; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
y = F.te.dt.year; F['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); F['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4]); F['mon'] = F.te.dt.to_period('M')
F['lATRP'] = np.log(F.ATRP); F['lFVOL'] = np.log(F.FVOL.clip(lower=.05)); F['lYZ'] = np.log(F.YZ20); F['lRVR'] = np.log(F.RVR.clip(lower=.05)); F['lS1'] = np.log(F.S1); F['lS2'] = np.log(F.S2.clip(lower=1e-3))
STATE = ['H10', 'PE64', 'HURST', 'VWAPD', 'VWAPS', 'lATRP', 'lYZ', 'lRVR', 'lS1', 'lS2', 'f', 'lFVOL', 'Q_PVOL', 'Q_PCALM', 'Q_H10', 'Q_HURST', 'Q_VWAPD']
VOLO = ['lATRP', 'lYZ', 'lRVR', 'f', 'lFVOL']
print(f'flips {len(F)} ({F.te.min():%Y-%m} .. {F.te.max():%Y-%m}); coverage: ' + ', '.join(f"{c} {F[c].notna().mean():.0%}" for c in STATE))
print('base hit rates (target before the -0.5 ATR stop, by the 2-4 day expiry): ' + ' | '.join(f"+{k} ATR {F[f'y{k}'].mean():.0%}" for k in K))
PR = {(nm, k): np.full(len(F), np.nan) for nm in ('state', 'vol', 'base') for k in K}
for m in sorted(F.mon.unique()):
    ms = m.to_timestamp(); te = F.index[F.mon == m]
    for k in K:
        known = F[F[f'rt{k}'] < ms].tail(3000)
        if len(known) < 1500: continue
        yk = known[f'y{k}'].astype(int).values
        if yk.min() == yk.max(): continue
        PR[('base', k)][te] = yk.mean()
        for nm, cols in (('state', STATE), ('vol', VOLO)):
            med = known[cols].median(); sc = StandardScaler().fit(known[cols].fillna(med).values)
            mdl = LogisticRegression(C=.3, max_iter=400).fit(sc.transform(known[cols].fillna(med).values), yk)
            PR[(nm, k)][te] = mdl.predict_proba(sc.transform(F.loc[te, cols].fillna(med).values))[:, 1]
for key, v in PR.items(): F[f'p_{key[0]}_{key[1]}'] = v
E = F[F['p_base_1.0'].notna()].copy(); print(f'out-of-sample flips {len(E)} from {E.te.min():%Y-%m}')
def bss(g, nm, k): return 1 - ((g[f'p_{nm}_{k}'] - g[f'y{k}']) ** 2).mean() / ((g[f'p_base_{k}'] - g[f'y{k}']) ** 2).mean()
print('\nLADDER: Brier skill vs the rolling base rate (state | vol-only), AUC state; train / test / eras')
for k in K:
    g = E.dropna(subset=[f'p_state_{k}']); tr, te = g[g.half == 'train'], g[g.half == 'test']
    ok = bss(tr, 'state', k) > 0 and bss(te, 'state', k) > 0 and bss(tr, 'state', k) > bss(tr, 'vol', k) and bss(te, 'state', k) > bss(te, 'vol', k)
    print(f"  +{k} ATR: state {bss(g, 'state', k):+.3f} (train {bss(tr, 'state', k):+.3f} test {bss(te, 'state', k):+.3f}) | vol-only {bss(g, 'vol', k):+.3f} (train {bss(tr, 'vol', k):+.3f} test {bss(te, 'vol', k):+.3f}) | AUC {roc_auc_score(g[f'y{k}'], g[f'p_state_{k}']):.3f}"
          + (f" {'PASS' if ok else 'fail'}" if k in (1.0, 1.5) else '') + ' | eras ' + ' '.join(f"{e} {bss(g[g.era == e], 'state', k):+.3f}" for e in ERAS))
# coefficients of the last fit for the 1.5 rung (what the state model leans on)
known = F[F['rt1.5'] < F.mon.max().to_timestamp()].tail(3000); med = known[STATE].median(); sc = StandardScaler().fit(known[STATE].fillna(med).values)
mdl = LogisticRegression(C=.3, max_iter=400).fit(sc.transform(known[STATE].fillna(med).values), known['y1.5'].astype(int).values)
print('\nlast-fit coefficients, +1.5 rung (standardised): ' + ' '.join(f"{c} {w:+.2f}" for c, w in sorted(zip(STATE, mdl.coef_[0]), key=lambda z: -abs(z[1]))))
# per-flip target
for nm in ('state', 'vol', 'base'):
    ev = np.vstack([E[f'p_{nm}_{k}'] * k - (1 - E[f'p_{nm}_{k}']) * .5 for k in K]).T; E[f'k_{nm}'] = np.array(K)[np.nanargmax(np.nan_to_num(ev, nan=-9), axis=1)]; E[f'ev_{nm}'] = np.nanmax(ev, axis=1)
    E[f'real_{nm}'] = [row[f"g{k}"] for (_, row), k in zip(E.iterrows(), E[f'k_{nm}'])]
print('\nSTOCK SIDE, per-flip target (realised ATRs a trade: target, -0.5 stop, or the expiry close):')
for lab, g in (('all flips, fixed +1.5', E.assign(real_fixed=E['g1.5'])), ):
    print(f"  {lab:30s} {g.real_fixed.mean():+.3f} ATR | train {g[g.half == 'train'].real_fixed.mean():+.3f} test {g[g.half == 'test'].real_fixed.mean():+.3f}")
for nm in ('state', 'vol', 'base'):
    for sel, msk in (('all flips', np.ones(len(E), bool)), ('EV > 0', E[f'ev_{nm}'] > 0), ('TOP fifth', E.TOP.values), ('TOP & EV > 0', E.TOP.values & (E[f'ev_{nm}'] > 0))):
        g = E[msk]; print(f"  {nm:5s} k* {sel:13s} n {len(g):5d} {g[f'real_{nm}'].mean():+.3f} ATR (fixed 1.5 on same {g['g1.5'].mean():+.3f}) | train {g[g.half == 'train'][f'real_{nm}'].mean():+.3f} test {g[g.half == 'test'][f'real_{nm}'].mean():+.3f} | k* mix " + ' '.join(f"{k}:{(g[f'k_{nm}'] == k).mean():.0%}" for k in K))
E.to_pickle('/home/claude/data911/ladder911.pkl')
