# 902 T1 extra angle (context, not a declared pass test): adds vs IWM from rank day to the first list (where front-running should sit now).
import pandas as pd, numpy as np
from lib902 import tstat
F = pd.read_pickle('/home/claude/data902/russell_adds.pkl'); P = pd.read_pickle('/home/claude/data902/daily.pkl'); iwm = P['IWM'].Close; days = iwm.index
RANK = {'2023': '2023-04-28', '2024': '2024-04-30', '2025': '2025-04-30', '2026': '2026-04-30', '2026D': '2026-10-30'}
out = []
for _, r in F.iterrows():
    if r.tk not in P: continue
    c = P[r.tk].Close.reindex(days); i0 = days.searchsorted(pd.Timestamp(RANK[r.recon])); i1 = days.searchsorted(r.list0)
    a, b = c.iloc[i0], c.iloc[min(i1, len(days) - 1)]
    if a > 0 and b > 0: out.append(dict(recon=r.recon, x=(b / a - 1) - (iwm.iloc[i1] / iwm.iloc[i0] - 1)))
X = pd.DataFrame(out)
print('rank day -> first list close, adds minus IWM (%):'); print(X.groupby('recon').x.agg(n='count', mean=lambda v: v.mean() * 100, med=lambda v: v.median() * 100, t=tstat).round(2).to_string())
