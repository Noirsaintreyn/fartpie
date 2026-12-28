"""907e (declared before results): NQ daily decision point as a position-size gate on the live book. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
F1 = pd.read_pickle('/home/claude/data907/out/flips907.pkl')['F1']; F1['nqd'] = F1.NQ_e.abs()
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
C = C.merge(F1[['tk', 'entry', 'h1', 'nqd']].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left'); bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:40s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
def era_stats(r): return ' | '.join(f"{e} Sh {mstats(r[(r.index.year >= a) & (r.index.year <= b)])[0]:.2f} DD {mstats(r[(r.index.year >= a) & (r.index.year <= b)])[2]:.1%}" for e, (a, b) in E3)
base, nb = book(); print(f'907e (book rows {len(C)}, decision-point share of candidates {(C.nqd <= .5).mean():.1%})'); print(fmt('LIVE', base, nb) + ' || ' + era_stats(base))
for nm, w in (('E1 NQ decision point 1.5x, 15m track', np.where(((C.nqd <= .5) & ~C.h1).values, 1.5, 1.0)), ('E1 NQ decision point 1.5x, both tracks', np.where((C.nqd <= .5).values, 1.5, 1.0)),
              ('E2 NQ extended >2 ATR 0.5x, 15m track', np.where(((C.nqd > 2) & ~C.h1).values, .5, 1.0))):
    r, n = book(w); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'} || " + era_stats(r))
