# 902 T3 extra angles (not declared as pass tests, context only): the two biggest levered-ETF names, last bar only, and move size buckets.
import pandas as pd, numpy as np
D = pd.read_pickle('/home/claude/data902/r902c.pkl')['D']
from lib902 import tstat
T0 = pd.Timestamp('2022-08-09')
for grp, tks in [('TSLA+NVDA', ['TSLA', 'NVDA']), ('COIN+PLTR+SMCI+HOOD', ['COIN', 'PLTR', 'SMCI', 'HOOD'])]:
    g = D[D.big & D.tk.isin(tks)]
    print(grp, {k: (len(v), round(v.cont.mean(), 2), round(tstat(v.cont), 2)) for k, v in g.groupby(g.index >= T0)})
D['q'] = D.groupby(['tk', 'yr']).m.transform(lambda s: pd.qcut(s.abs().rank(method='first'), 5, labels=False))
print('lev post continuation by |move| quintile (bp):', D[D.lev & D.post].groupby('q').cont.mean().round(2).to_dict())
print('lev pre  continuation by |move| quintile (bp):', D[D.lev & ~D.post].groupby('q').cont.mean().round(2).to_dict())
