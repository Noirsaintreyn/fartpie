"""872c: the large-cap book (live rules) skipping candidates whose 30-day skew moved toward puts over the 5 days before the flip (trailing put-ward fifth; names without chains kept)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
K = pd.read_pickle('/home/claude/data867/skew872.pkl'); K = K[K.ATM.between(.03, 3)].copy(); K['dRR5'] = K.groupby('tk').RR25.diff(5)
Ks = K.rename(columns={'day': 'kd'}); Ks['kd'] = pd.to_datetime(Ks.kd).astype('datetime64[ns]'); Ks = Ks.sort_values('kd')
C = pd.read_pickle('/home/claude/data833/c851.pkl').reset_index(drop=True); C['row'] = np.arange(len(C)); C['d0'] = C.entry.dt.normalize().astype('datetime64[ns]')
M = pd.merge_asof(C.sort_values('d0'), Ks[['tk', 'kd', 'dRR5']], left_on='d0', right_on='kd', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('row')
C['dRR5'] = M.dRR5.values; C['t'] = C.entry
src = open('xs/report_851_book.py').read(); ns = {'C': C, 'bd': pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())}
exec("import numpy as np, pandas as pd\nfrom report_740_afml_lc import verdict, ec, E3\nfrom report_718_intraday_learner import mstats\n" + src[src.index('def book('):src.index('def fmt(')] + src[src.index('def fmt('):src.index('CONF = ')], ns)
book, fmt, verdict = ns['book'], ns['fmt'], ns['verdict']; base, n0 = book(C); print(fmt('base', base, n0))
o = np.argsort(C.entry.values, kind='stable'); t = C.entry.values[o]; v = C.dRR5.values[o]; pct = np.full(len(C), np.nan)
for j in range(len(o)):
    lo = np.searchsorted(t, t[j] - np.timedelta64(365, 'D')); h = v[lo:j]; h = h[np.isfinite(h)]
    if len(h) >= 200 and np.isfinite(v[j]): pct[o[j]] = (h < v[j]).mean()
for q in (.2, .1):
    skip = pct < q; r, n = book(C[~skip]); ok, ne, pv = verdict(r, base, ns['bd'])
    print(fmt(f'skip put-ward skew change (bottom {q:.0%})', r, n) + f" | skipped {skip.sum():,} candidates (they averaged {C.ret[skip].mean():+.2%}) | eras {ne}/3 P {pv:.0%} -> {'PASS' if ok else 'fail'}")
