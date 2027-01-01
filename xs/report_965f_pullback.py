"""965f (exploratory, declared before era results): daily PULLBACK combo = W bull, D bear, 4h bull, 1h bull at a 5m long flip."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
R_ = pd.read_pickle('/home/claude/data938/xrf965.pkl'); R_['yr'] = R_.t.dt.year; R_['half'] = np.where(R_.yr.between(2019, 2021), 'train', 'test')
R_['era'] = pd.cut(R_.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
R_['ALIGN'] = R_.ema100_4h > 0; R_['RULE'] = (R_.dl_4h > .34) & (R_.since_D > 3.38) & (R_.since_D <= 4.48)
PB = (R_.rg_W == 1) & (R_.rg_D == -1) & (R_.rg_4h == 1) & (R_.rg_1h == 1); R_['wk'] = R_.t.dt.to_period('W')
SETS = {'PULLBACK': PB, 'PULLBACK, 15m bull': PB & (R_.rg_15m == 1), 'PULLBACK, 15m bear': PB & (R_.rg_15m == -1),
        'PULLBACK + 4h room': PB & (R_.dl_4h > .34), '964c rule': R_.RULE, 'ALIGN': R_.ALIGN}
def st(g, x):
    return (f"n {len(g):5d} ({g.groupby(['tk', 'wk']).ngroups:4d} stock-wks) win {(g[f'ret_{x}'] > 0).mean():4.0%} ret {g[f'ret_{x}'].mean():+6.2%} "
            f"med {g[f'ret_{x}'].median():+6.2%} XRF {g[f'XRF_{x}'].mean():+5.2f} worst5% {g[f'ret_{x}'].quantile(.05):+6.1%} hold {(g[f'hold_{x}'] / 78).median():4.1f}d")
print(f"965f PULLBACK combo: W bull, D bear, 4h bull, 1h bull at a 5m long flip. Share of all 5m long flips: {PB.mean():.1%}")
for x in ('X1', 'X2'):
    print(f"\n== exit {x}")
    for nm, m in SETS.items():
        print(f"  {nm:20s} train {st(R_[m & (R_.half == 'train')], x)}\n  {'':20s} test  {st(R_[m & (R_.half == 'test')], x)}")
    print("  by era (win / return / stock-weeks):")
    for nm in ('PULLBACK', 'PULLBACK + 4h room', '964c rule', 'ALIGN'):
        m = SETS[nm]; cells = []
        for e, g in R_.groupby('era', observed=True):
            s = g[m[g.index]]; cells.append(f"{e} {(s[f'ret_{x}'] > 0).mean():3.0%}/{s[f'ret_{x}'].mean():+6.2%}/{s.groupby(['tk', 'wk']).ngroups:3d}")
        print(f"    {nm:20s} " + ' ; '.join(cells))
    ne = 0; tot = 0
    for e, g in R_.groupby('era', observed=True):
        a, b = g[PB[g.index]], g[g.RULE]
        if len(a) < 30: continue
        tot += 1; ne += (a[f'ret_{x}'] > 0).mean() > (b[f'ret_{x}'] > 0).mean() and a[f'ret_{x}'].mean() > b[f'ret_{x}'].mean()
    print(f"  PULLBACK beats the 964c rule on win AND return in {ne}/{tot} eras -> {'PASS' if ne >= 4 else 'fail'} (exploratory)")
    # one entry per stock-week (first flip) to strip the clustering
    f1 = R_[PB].sort_values('t').groupby(['tk', 'wk']).head(1)
    print(f"  first entry per stock-week only: train {st(f1[f1.half == 'train'], x)}\n  {'':31s}test  {st(f1[f1.half == 'test'], x)}")
    print("  by year (first entry per stock-week): " + ' ; '.join(f"{y} {(g[f'ret_{x}'] > 0).mean():.0%}/{g[f'ret_{x}'].mean():+.1%}/n{len(g)}" for y, g in f1.groupby('yr')))
    print("  by stock, test, first entry per stock-week (top/bottom 5 by mean return, n>=4): ")
    bs = f1[f1.half == 'test'].groupby('tk')[f'ret_{x}'].agg(['count', 'mean', lambda s: (s > 0).mean()]); bs = bs[bs['count'] >= 4].sort_values('mean')
    print('    ' + ' , '.join(f"{k} {r['mean']:+.1%} ({int(r['count'])})" for k, r in bs.tail(5).iloc[::-1].iterrows()) + '  ||  ' + ' , '.join(f"{k} {r['mean']:+.1%} ({int(r['count'])})" for k, r in bs.head(5).iterrows()))
    print(f"    share of stocks with a positive mean: {(bs['mean'] > 0).mean():.0%} of {len(bs)}")
