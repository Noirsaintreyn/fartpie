"""909 results: option returns on top expected-move 15m flips + generic prop sim. Run from the repo root: python3 -I xs/report_909b_results.py"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import os
O = pd.concat([pd.read_pickle(f) for f in ('/home/claude/data909/opt909.pkl', '/home/claude/data909/opt909_D.pkl') if os.path.exists(f)]); O = O[np.isfinite(O.ret_c) & np.isfinite(O.ret_n)].copy()
y = O.te.dt.year; O['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
O['hold_h'] = (O.tx - O.te).dt.total_seconds() / 3600; O['sameday'] = O.tx.dt.normalize() == O.te.dt.normalize()
O['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4])
def st(g, c='ret_c'):
    if len(g) < 10: return 'n<10'
    w = g[c] > 0; return f"n {len(g):5d} mean {g[c].mean():+7.1%} med {g[c].median():+7.1%} win {w.mean():4.0%} avgW {g[c][w].mean():+7.1%} avgL {g[c][~w].mean():+6.1%}"
print(f'option trades {len(O)} over {O.tk.nunique()} names; expired before the vector exit: {O.expired.mean():.1%}; median DTE W {O[O["var"] == "W-ATM"].dte.median():.0f} / M {O[O["var"] == "M-ATM"].dte.median():.0f}')
for vn in ('D-ATM', 'W-ATM', 'W-OTM', 'M-ATM'):
    V = O[O['var'] == vn]
    print(f'\n######## {vn}  (median premium ${V.prem.median() * 100:,.0f}/contract, median IV {V.iv.median():.0%}, median half-spread {V.spread.median():.1%})')
    for lab, g in (('TOP10 (90th pct)', V[V.TOP10]), ('TOP fifth', V[V.TOP]), ('rest', V[~V.TOP])):
        print(f'  {lab:16s} CONS {st(g)} | NEUTRAL mean {g.ret_n.mean():+.1%} | stock ret {g.stock_ret.mean():+.2%} win {(g.stock_ret > 0).mean():.0%}')
    print('  by forecast fifth (CONS mean / win): ' + ' | '.join(f"Q{int(k)} {g.ret_c.mean():+.1%} / {(g.ret_c > 0).mean():.0%} (n {len(g)})" for k, g in V.groupby('q')))
    for lab, msk in (('TOP', V.TOP), ('TOP10', V.TOP10)):
        g = V[msk]; tr, te = g[g.half == 'train'], g[g.half == 'test']; rest = V[~V.TOP]
        ok = tr.ret_c.mean() > 0 and te.ret_c.mean() > 0 and g.ret_c.mean() > rest.ret_c.mean()
        print(f"  {lab:5s} CONS train {tr.ret_c.mean():+.1%} (n {len(tr)}) test {te.ret_c.mean():+.1%} (n {len(te)}) -> {'PASS' if ok else 'fail'} | eras " +
              ' '.join(f"{e} {g[g.era == e].ret_c.mean():+.1%}/{(g[g.era == e].ret_c > 0).mean():.0%} n{(g.era == e).sum()}" for e in ERAS))
    g = V[V.TOP]; print(f"  SPEED (TOP): median hold {g.hold_h.median():.1f} h, same-day exits {g.sameday.mean():.0%} | same-day CONS {st(g[g.sameday])} | multi-day CONS {st(g[~g.sameday])}")
