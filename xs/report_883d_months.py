"""883d: the afternoon fix -> close leg by month type (MSCI review months / quarter-ends / other) (IDEOLOGY 883d)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_883c_fx_leads.py').read(); exec(src[:src.index('print(f"(a) HIS FX LEG')]); exec(src[src.index('# (b) NQ leads 2014+'):src.index('print(f"\\n(b) NQ LEADS')])
N['mt'] = np.select([N.ld.dt.month.isin([2, 5, 8, 11]), N.ld.dt.month.isin([3, 6, 9, 12])], ['MSCI review (Feb/May/Aug/Nov)', 'quarter-end (Mar/Jun/Sep/Dec)'], 'other (Jan/Apr/Jul/Oct)')
X = N.dropna(subset=['pm', 'rel_ACWX']).copy(); X['p'] = -np.sign(X.rel_ACWX) * X.pm; X['pa'] = -np.sign(X.spym) * X.am
for mt, g in X.groupby('mt'):
    b = g[g.mag == 1]
    print(f"  {mt:32s} afternoon REL rule {g.p.mean():+6.1f} pts (n {len(g)}, win {(g.p > 0).mean():.0%}) | big |REL| {b.p.mean():+6.1f} (n {len(b)}, win {(b.p > 0).mean():.0%}) | morning SPY-MTD rule {g.pa.mean():+6.1f}")
b = X[X.mag == 1]; print(f"  big |REL| all months: {b.p.mean():+.1f} pts, n {len(b)}, win {(b.p > 0).mean():.0%} | by era " + ' '.join(f"{e} {g.p.mean():+.1f} ({len(g)})" for e, g in b.groupby('erb')))
