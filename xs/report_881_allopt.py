"""881: same-bar orderings with every per-trade options read Rey named (IDEOLOGY 881)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_875_fullopt.py').read(); _p = src[:src.index("C['R0'] = C.RATIO;")]; _p = _p.replace(_p[_p.index('print("(1) per trade'):_p.index('def tpct')], ''); exec(_p)
P = {c: tpct(c) for c in ['RATIO', 'PCVP', 'SKWP', 'CHMP', 'dSKW5']}; cw = 1 - P['dSKW5']
C['R0'] = C.RATIO; C['R6'] = P['RATIO'] + P['SKWP']; C['R10'] = P['RATIO'] + P['SKWP'] + P['CHMP']; C['R11'] = C.R10 + P['PCVP']; C['R12'] = C.R11 + cw; C['R13'] = P['RATIO'] + P['CHMP'] + P['PCVP'] + cw
C['R10w'] = 2 * P['RATIO'] + P['SKWP'] + P['CHMP']; C['R12w'] = 4 * P['RATIO'] + P['SKWP'] + P['CHMP'] + P['PCVP'] + cw
exec(src.split('\n')[48])
base, tk0, _ = book(C, 'R0'); dd0, _ = mtm(C.loc[tk0]); c0 = mstats(base)
print(fmt('R0 options ratio (live)', base, len(tk0)) + f" | DD marked daily {dd0:6.1%} | " + ' '.join(f"{e} {ec(base, a, b):+.2%}" for e, (a, b) in E3))
for key, nm in (('R6', 'R6 ratio + put-skewed'), ('R10', 'R10 + high charm'), ('R11', 'R11 + charm + put-heavy'), ('R12', 'R12 + charm + put-heavy + skew moving'),
                ('R13', 'R13 charm + put-heavy + skew moving'), ('R10w', 'R10w ratio x2 + skew + charm'), ('R12w', 'R12w ratio x4 + all four')):
    r, tk_, _ = book(C, key); ok, ne, pv = verdict(r, base, bd); dd, _ = mtm(C.loc[tk_]); c = mstats(r)
    eras = {e: (ec(r, a, b), ec(base, a, b)) for e, (a, b) in E3}; worse = [e for e, (x, y) in eras.items() if x < y - .001]
    better = c[0] > c0[0] and c[1] >= c0[1] and dd >= dd0 and all(e == '22-23' for e in worse)
    print(fmt(nm, r, len(tk_)) + f" | DD marked daily {dd:6.1%} | " + ' '.join(f"{e} {x:+.2%}" for e, (x, y) in eras.items()) + f" | 740 {ne}/3 P {pv:.0%} | WHOLE-BOOK: {'BETTER' if better else 'no'}")
