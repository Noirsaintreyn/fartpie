"""935b: live book + second-chance HL entries for candidates the book skipped. Run from repo root after 935 (uses its saved signals)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True); S = pd.read_pickle('/home/claude/data928/hlbook935.pkl')
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def run(extra=None):
    ev = [(e, 0, -r_, h1, tk, x, ret, cid) for cid, (e, x, ret, r_, h1, tk) in enumerate(zip(C.entry, C.exit, C.ret, C.RATIO, C.h1, C.tk))]
    took = set(); op = []; pnl = {}; n = 0; w = 0; n2 = 0
    ev.sort(key=lambda z: (z[0], z[1], z[2], z[3], z[4]))
    queue = []
    if extra is not None:
        ex = extra.set_index('cid')
        queue = sorted([(row.entry, 1, -C.RATIO[cid], C.h1[cid], C.tk[cid], C.exit[cid], row.ret, cid) for cid, row in ex.iterrows()], key=lambda z: (z[0], z[2]))
    allev = sorted(ev + queue, key=lambda z: (z[0], z[1], z[2], z[3], z[4]))
    for e, kind, _, _, _, x, ret, cid in allev:
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        if kind == 1 and cid in took: continue
        if kind == 0 or cid not in took:
            took.add(cid); op.append(x); n += 1; w += ret > 0; n2 += kind; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + ret / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n, w / n, n2
def fmt(nm, r, n, w, n2):
    c = mstats(r); return f"  {nm:26s} trades {n:5d} (2nd-chance {n2:4d}) win {w:5.1%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base = run(); print(fmt('LIVE', *base))
for v in ('E2p5', 'E4'):
    r = run(S[S['var'] == v]); ok, ne, p = verdict(r[0], base[0], bd); print(fmt(f'LIVE + {v} 2nd chance', *r) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
