"""877b/c: the book with options ratio / flow / vega-vanna exits + entry-side check (IDEOLOGY 877b, 877c)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_877_disagree.py').read(); src = src.replace("pd.read_pickle('/home/claude/data833/c877.pkl')", "pd.read_pickle('/home/claude/data833/c877d.pkl')")
src = src.replace("RULES = ['VWAP', 'RS', 'BURST', 'LTF', 'OPT', 'ANY2']", "RULES = ['RAT1', 'RAT2', 'RAT3', 'PCVH', 'PCVL', 'SKW', 'RR', 'VCS', 'VNAF', 'VNAOI', 'PAIR1', 'PAIR2', 'PAIR3']")
exec(src)
print('\nside check - the live book\'s taken trades by the entry-day (prior completed day) value, fifths within each name\'s own 252 days (Q1 low ... Q5 high):')
D = pd.read_pickle('/home/claude/data867/greekflow877.pkl'); pc = lambda s: s.rolling(252, min_periods=120).rank(pct=True)
D = D.sort_values(['tk', 'day']); g = D.groupby('tk')
D['VCSp'] = g.VCS.transform(pc); D['VNAFp'] = g.VNAF.transform(pc); D['dVNAOIp'] = g.VNAOI.transform(lambda s: pc(s.diff(5))); D['VEGp'] = g.vv.transform(pc)
T0 = T0.copy(); T0['d0'] = T0.entry.dt.normalize().astype('datetime64[ns]'); T0['row'] = np.arange(len(T0)); D['day'] = D.day.astype('datetime64[ns]')
M = pd.merge_asof(T0.sort_values('d0'), D[['tk', 'day', 'VCSp', 'VNAFp', 'dVNAOIp', 'VEGp']].sort_values('day'), left_on='d0', right_on='day', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('row')
M['yr'] = M.entry.dt.year
for c in ['VCSp', 'VNAFp', 'dVNAOIp', 'VEGp']:
    q = pd.cut(M[c], [0, .2, .4, .6, .8, 1.0001], labels=['Q1', 'Q2', 'Q3', 'Q4', 'Q5']); s = M.groupby(q).ret.agg(['mean', 'size'])
    top, rest = M[M[c] > .8], M[(M[c] <= .8) & M[c].notna()]; bot = M[M[c] <= .2]
    yrs = M[M[c].notna()].groupby('yr').apply(lambda x: (x.loc[x[c] > .8, 'ret'].mean() > x.loc[x[c] <= .8, 'ret'].mean()))
    print(f"  {c:8s} " + ' '.join(f"{k} {v['mean']:+.2%} (n{int(v['size'])})" for k, v in s.iterrows()) + f" | top fifth beats rest in {int(yrs.sum())}/{len(yrs)} yrs | covered {M[c].notna().mean():.0%}")
