"""883b: NQ 15m vector flips after the fix on month-end, aligned with the REL flow (IDEOLOGY 883b)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_883_monthend_fix.py').read(); exec(src[:src.index('print(f"month-ends')]); exec(src[src.index('# (P2) NQ 15m vector flips'):src.index('W = T[T.inwin]')])
T['endm'] = T.end.dt.hour * 60 + T.end.dt.minute; T['fixd'] = T.day.map(fixmap).fillna(T.day + pd.Timedelta('11h'))
for lab, win, sig in (('after the fix -> 15:45, REL flow', (T.end > T.fixd) & (T.endm <= 15 * 60 + 45), 'rel'), ('09:45 -> fix, SPY-MTD flow', (T.endm >= 9 * 60 + 45) & (T.end <= T.fixd), 'spym')):
    W = T[win].copy(); W['sig'] = W.day.map(Em[sig]); W['state'] = np.where(~W.isld, 'other days', np.where(W.side == -np.sign(W.sig), 'LD ALIGNED with flow', 'LD AGAINST flow'))
    print(f"\nNQ 15m vector flips, signal bar closing {lab}: points per contract to the vector exit (flat 16:00)")
    for st in ['LD ALIGNED with flow', 'LD AGAINST flow', 'other days']:
        x = W[W.state == st]
        print(f"  {st:22s} n {len(x):5d} {x.pts.mean():+6.2f} pts | median {x.pts.median():+.2f} | win {(x.pts > 0).mean():.0%} | train {x[x.split == 'train'].pts.mean():+.2f} (n {(x.split == 'train').sum()}) test {x[x.split == 'test'].pts.mean():+.2f} | longs {x[x.side == 1].pts.mean():+.2f} shorts {x[x.side == -1].pts.mean():+.2f}")
    a = W[W.state == 'LD ALIGNED with flow']; print('  aligned by year: ' + ' '.join(f"{y} {g.pts.sum():+.0f} ({len(g)})" for y, g in a.groupby('yr')))
