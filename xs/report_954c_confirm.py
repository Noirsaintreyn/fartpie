"""954c (declared in IDEOLOGY before viewing): LONG E2H vs noise and vs B1 on the recent Yahoo 5m (HTF 1h, 4h) and 1m (HTF 1h) stock data."""
import sys, numpy as np, pandas as pd
def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
for part, hts in (('B5', ('1h', '4h')), ('B1', ('1h',))):
    E = pd.read_pickle(f'/home/claude/data938/rej954{part}.pkl'); E['R'] = E.R.clip(-10, 10); E['WIN'] = (E.R > 0).astype(float)
    print(f"954c {part}: {E.tk.nunique()} names, {E[E.src == 'real'].t.min():%Y-%m-%d} to {E[E.src == 'real'].t.max():%Y-%m-%d}")
    for hn in hts:
        print(f'  == HTF {hn}  (cells: n real | WIN real/noise | R real/noise (diff, t) | mean return real | median peak R real/noise)')
        res = {}
        for sd in (1, -1):
            for arm in ('B0', 'E1L', 'E2L', 'B1', 'E1H', 'E2H'):
                g = E[(E.htf == hn) & (E.arm == arm) & (E.side == sd)]; a, b = g[g.src == 'real'], g[g.src == 'null']
                if len(a) < 20: print(f"     {'L' if sd == 1 else 'S'} {arm:4s} n {len(a)} too few"); continue
                d = a.R.mean() - b.R.mean(); t = wt(a.R, b.R); res[(sd, arm)] = (d, t, a.ret.mean())
                print(f"     {'L' if sd == 1 else 'S'} {arm:4s} n {len(a):5d} | WIN {a.WIN.mean():.0%}/{b.WIN.mean():.0%} | R {a.R.mean():+.2f}/{b.R.mean():+.2f} ({d:+.2f}, t {t:+.1f}) | ret {a.ret.mean():+.2%} | peak {a.peak.median():.2f}/{b.peak.median():.2f}")
        if (1, 'E2H') in res and (1, 'B1') in res:
            d, t, r = res[(1, 'E2H')]; db, _, rb = res[(1, 'B1')]; ok = d > 0 and t >= 2 and d > db and r > rb
            print(f"     -> LONG E2H: real-minus-noise {d:+.2f} (t {t:+.1f}) vs B1 {db:+.2f}; return {r:+.2%} vs {rb:+.2%} -> {'PASS' if ok else 'FAIL'}")
