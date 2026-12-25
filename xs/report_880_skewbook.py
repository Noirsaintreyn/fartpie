"""880: same-bar book orderings with put skew, wider coverage, judged by Rey's whole-book rule (IDEOLOGY 880)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_875_fullopt.py').read(); _p = src[:src.index("C['R0'] = C.RATIO;")]; _p = _p.replace(_p[_p.index('print("(1) per trade'):_p.index('def tpct')], '') if 'print("(1) per trade' in _p else _p; exec(_p)
K = pd.read_pickle('/home/claude/data867/skew872.pkl'); K = K[K.ATM.between(.03, 3)].sort_values(['tk', 'day']).copy()
pc = lambda s: s.rolling(252, min_periods=120).rank(pct=True)
K['PSKp'] = K.groupby('tk').apply(lambda g: pc(g.IVP25 - g.ATM)).reset_index(level=0, drop=True); K['TILTp'] = K.groupby('tk').apply(lambda g: pc(g.IVC25 - g.IVP25)).reset_index(level=0, drop=True)
K['kd'] = pd.to_datetime(K.day).astype('datetime64[ns]'); C['row'] = np.arange(len(C)); C['d0'] = C.entry.dt.normalize().astype('datetime64[ns]')
M = pd.merge_asof(C.sort_values('d0'), K[['tk', 'kd', 'PSKp', 'TILTp']].sort_values('kd'), left_on='d0', right_on='kd', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('row')
C['PSKp'] = M.PSKp.values; C['TILTn'] = 1 - M.TILTp.values; C['SKWU'] = C.SKWP.where(C.SKWP.notna(), C.PSKp)
print(f"coverage of book candidates: opt_feat skew {C.SKWP.notna().mean():.0%} | chain put skew {C.PSKp.notna().mean():.0%} | union {C.SKWU.notna().mean():.0%}")
P = {c: tpct(c) for c in ['RATIO', 'SKWP', 'PSKp', 'SKWU', 'TILTn']}
C['R0'] = C.RATIO; C['R6'] = P['RATIO'] + P['SKWP']; C['R6b'] = P['RATIO'] + P['PSKp']; C['R6c'] = P['RATIO'] + P['SKWU']; C['R6t'] = P['RATIO'] + P['TILTn']
exec(src.split('\n')[48])
base, tk0, _ = book(C, 'R0'); dd0, _ = mtm(C.loc[tk0]); c0 = mstats(base)
print(fmt('R0 options ratio (live)', base, len(tk0)) + f" | DD marked daily {dd0:6.1%} | " + ' '.join(f"{e} {ec(base, a, b):+.1%}" for e, (a, b) in E3))
for key, nm in (('R6', 'R6 ratio + put-skewed (23 names)'), ('R6b', 'R6b ratio + chain put skew (38)'), ('R6c', 'R6c ratio + put skew (union)'), ('R6t', 'R6t ratio + put tilt (38)')):
    r, tk_, _ = book(C, key); ok, ne, pv = verdict(r, base, bd); dd, _ = mtm(C.loc[tk_]); c = mstats(r)
    eras = {e: (ec(r, a, b), ec(base, a, b)) for e, (a, b) in E3}; worse = [e for e, (x, y) in eras.items() if x < y]
    better = c[0] > c0[0] and c[1] >= c0[1] and dd >= dd0 and all(e == '22-23' for e in worse)
    print(fmt(nm, r, len(tk_)) + f" | DD marked daily {dd:6.1%} | " + ' '.join(f"{e} {x:+.1%}" for e, (x, y) in eras.items()) + f" | 740: eras {ne}/3 P {pv:.0%} {'PASS' if ok else 'fail'} | WHOLE-BOOK: {'BETTER' if better else 'no'}")
print('\nexact era CAGR and how many taken trades differ from the live book, by era:')
s0 = set(tk0)
for key in ('R6', 'R6b', 'R6t'):
    r, tk_, _ = book(C, key); s1 = set(tk_)
    out = []
    for e, (a, b) in E3:
        ina = lambda ix: (C.loc[list(ix), 'entry'] >= pd.Timestamp(a)) & (C.loc[list(ix), 'entry'] <= pd.Timestamp(b) + pd.Timedelta('1D'))
        add, drop = s1 - s0, s0 - s1; na, nd = int(ina(add).sum()) if add else 0, int(ina(drop).sum()) if drop else 0
        out.append(f"{e} {ec(r, a, b):+.3%} vs {ec(base, a, b):+.3%} (swapped in {na}, out {nd})")
    print(f"  {key}: " + ' | '.join(out))
cand = C.groupby(C.entry.dt.year).SKWP.apply(lambda s: s.notna().mean()); print('  skew coverage of candidates by year:', cand.round(2).to_dict())
