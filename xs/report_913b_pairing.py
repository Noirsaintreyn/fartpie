import sys, numpy as np, pandas as pd; sys.path.insert(0, 'xs')
from report_740_afml_lc import verdict
C = pd.read_pickle('/home/claude/data912/out/cand913.pkl'); m = C.entry.dt.to_period('M'); last = C[m >= m.max() - 12]
print('latest 12-month tercile cutoffs (bottom / top):')
for c in ('OI4', 'NEAR', 'FH'): print(f"  {c}: {last[c].quantile(1/3):+.4f} / {last[c].quantile(2/3):+.4f}")
print('pairing with stock entropy (exploratory): OI4 tercile x stock LOW entropy')
for (t, l), g in C.dropna(subset=['OI4_t', 'LOWs']).groupby(['OI4_t', 'LOWs']):
    if t != 1: print(f"  OI {'top' if t == 2 else 'bottom'} stock {'LOW' if l else 'HIGH'}: n {len(g)} ret {g.ret.mean():+.2%} win {(g.ret > 0).mean():.0%} NEVER {g.NEVER.mean():.0%} MFE {g.mfe_atr.mean():+.2f}")
print('by volatility (ATRP15 tercile) x OI4 top/bottom:')
q = pd.qcut(C.ATRP15.rank(method='first'), 3, labels=['low vol', 'mid vol', 'high vol'])
for (v, t), g in C.dropna(subset=['OI4_t']).groupby([q, 'OI4_t']):
    if t != 1: print(f"  {v:8s} OI {'top' if t == 2 else 'bottom'}: n {len(g)} ret {g.ret.mean():+.2%} NEVER {g.NEVER.mean():.0%} MFE {g.mfe_atr.mean():+.2f}")
