"""954 follow-up (exploratory, after the declared verdicts): LONG side by halves and eras, HTF-trade arms vs B1. Reads rej954A.pkl."""
import numpy as np, pandas as pd
E = pd.read_pickle('/home/claude/data938/rej954A.pkl'); E['yr'] = E.t.dt.year; E['R'] = E.R.clip(-10, 10); E['WIN'] = (E.R > 0).astype(float)
E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test'); E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
L = E[E.side == 1]
print('954 LONGS (exploratory). cells: real-minus-noise R (train / test) | WIN real/noise test | mean return real test | eras with real-minus-noise R > 0')
for hn in ('1h', '4h', 'D', 'W'):
    print(f'  == HTF {hn}')
    for arm in ('B0', 'E1L', 'E2L', 'B1', 'E1H', 'E2H'):
        g = L[(L.htf == hn) & (L.arm == arm)]; hv = []
        for hf in ('train', 'test'):
            a, b = g[(g.src == 'real') & (g.half == hf)], g[(g.src == 'null') & (g.half == hf)]; hv.append((a.R.mean() - b.R.mean(), a.WIN.mean(), b.WIN.mean(), a.ret.mean(), len(a)))
        es = []
        for e, q in g.groupby('era'):
            a, b = q[q.src == 'real'], q[q.src == 'null']
            if len(a) >= 15: es.append(f"{e} {a.R.mean() - b.R.mean():+.2f}")
        print(f"     {arm:4s} train {hv[0][0]:+.2f} (n {hv[0][4]}) test {hv[1][0]:+.2f} (n {hv[1][4]}) | test WIN {hv[1][1]:.0%}/{hv[1][2]:.0%} | test ret {hv[1][3]:+.2%} train ret {hv[0][3]:+.2%} | " + ' '.join(es))
