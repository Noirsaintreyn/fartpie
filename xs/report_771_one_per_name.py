"""771: one slot per name in the large-cap book (declared in IDEOLOGY.md before results)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
T = pd.read_pickle(SP + 't713A.pkl')['T'].copy()
T = T[T.entry >= '2019-01-01'].copy(); T['track'] = np.where(T.h1, '1h', '15m')
T = T.sort_values(['entry', 'ratio', 'track', 'tk'], ascending=[True, False, True, True], kind='stable').reset_index(drop=True)
bd = pd.bdate_range(T.entry.min().normalize(), T.exit.max().normalize()); K = 6

def book(one):
    op = []; pnl = {}; n = 0; dup = []
    for e, x, r, tk in zip(T.entry.values, T.exit.values, T.ret.values, T.tk.values):
        op = [o for o in op if o[0] > e]
        if len(op) >= K: continue
        held = any(o[1] == tk for o in op)
        if one and held: continue
        if held: dup.append(r)
        op.append((x, tk)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / K
    return pd.Series(pnl).reindex(bd).fillna(0.0), n, dup

rb, nb, dup = book(False); r1, n1, _ = book(True)
for nm, r, n in (('BASE (both tracks)', rb, nb), ('ONE per name', r1, n1)):
    c = mstats(r); print(f"  {nm:20s} trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3))
ok, ne, p = verdict(r1, rb, bd); print(f"  ONE vs BASE: eras {ne}/3, bootstrap P {p:.0%} -> {'PASS' if ok else 'fail'}")
print(f"  BASE took {len(dup)} trades in a name it already held ({len(dup) / nb:.1%} of its trades); their mean return {np.mean(dup):+.2%}, win {np.mean(np.array(dup) > 0):.0%} (all BASE trades mean {T.ret.mean():+.2%})")
