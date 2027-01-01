"""974d H6 (declared): the tree on extended-hours vectors vs the RTH tree."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
def tree(D):
    D = D.copy(); D['PB'] = (D.rg_W == 1) & (D.rg_D == -1) & (D.rg_4h == 1) & (D.rg_1h == 1); D['RU'] = (D.dl_4h > .34) & (D.since_D > 3.38) & (D.since_D <= 4.48)
    D = D[D.PB | D.RU].copy(); D['yr'] = D.t.dt.year; D['per'] = np.where(D.yr <= 2021, '2018-21', '2022+'); D['era'] = pd.cut(D.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26']); return D
V = {'RTH tree (current)': tree(pd.read_pickle('/home/claude/data938/b967.pkl')), 'ETH (a): ext-hours higher TFs + exits, same RTH 5m entries': tree(pd.read_pickle('/home/claude/data938/b974a.pkl')),
     'ETH (b): + ext-hours 5m vector, RTH entries': tree(pd.read_pickle('/home/claude/data938/b974b.pkl'))}
def st(g): return dict(win=(g.ret_X1 > 0).mean(), pk=g.peak_X1.median(), mean=g.ret_X1.mean(), lr=lr(g.ret_X1).mean(), w5=g.ret_X1.quantile(.05), big=(g.ret_X1 <= BIG).mean(), n=len(g), pb=g.PB.mean())
def fs(d): return f"win {d['win']:4.0%} peak {d['pk']:+6.2%} mean {d['mean']:+6.2%} log {d['lr']:+6.2%} worst5% {d['w5']:+6.1%} big {d['big']:5.1%} n {d['n']:6d} (pullback {d['pb']:.0%})"
print("974d H6: the tree on EXTENDED-HOURS (04:00-20:00) vectors vs the RTH tree (X1)")
for k, D in V.items():
    print(f"\n  {k}\n    all      {fs(st(D))}\n" + '\n'.join(f"    {p:8s} {fs(st(D[D.per == p]))}" for p in ('2018-21', '2022+')))
    print("    eras: " + ' ; '.join(f"{e} {st(g)['win']:.0%}/{st(g)['lr']:+.1%}" for e, g in D.groupby('era', observed=True)))
base = V['RTH tree (current)']; qb = np.quantile(base.dl_4h.dropna(), [0, .2, .4, .6, .8, 1]); qb[0], qb[-1] = -np.inf, np.inf
for k in list(V)[1:]:
    D = V[k]; ok = all(st(D[D.per == p])['win'] > st(base[base.per == p])['win'] and st(D[D.per == p])['lr'] > st(base[base.per == p])['lr'] for p in ('2018-21', '2022+'))
    ne = sum(st(D[D.era == e])['win'] > st(base[base.era == e])['win'] and st(D[D.era == e])['lr'] > st(base[base.era == e])['lr'] for e in base.era.cat.categories)
    nb = 0; bl = []
    for i in range(5):
        a, b = D[(D.dl_4h > qb[i]) & (D.dl_4h <= qb[i + 1])], base[(base.dl_4h > qb[i]) & (base.dl_4h <= qb[i + 1])]; q = st(a)['win'] > st(b)['win'] and st(a)['lr'] > st(b)['lr']; nb += q
        bl.append(f"Q{i + 1} {st(a)['win']:.0%}/{st(a)['lr']:+.1%} vs {st(b)['win']:.0%}/{st(b)['lr']:+.1%}{'*' if q else ''}")
    m = D.merge(base[['tk', 't']], on=['tk', 't'], how='inner'); print(f"\n  {k} vs RTH: periods {'both better' if ok else 'not both'}, eras {ne}/5, stop-distance buckets {nb}/5 -> {'PASS' if ok and ne >= 4 and nb >= 4 else 'fail'}\n    buckets: " + ' ; '.join(bl) + f"\n    overlap with the RTH tree's trades: {len(m)} of {len(D)}")
