"""906d (declared in IDEOLOGY before results): QQQ 0DTE short-gamma as a position-size gate on the live large-cap book (905 harness). Run from the repo root: python3 xs/report_906d_book_gate.py"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True); C['day'] = pd.to_datetime(C.entry).dt.normalize()
Z = pd.read_csv('/home/claude/data906/feat0/QQQ.csv', parse_dates=['date', 'nd']); B = Z.dropna(subset=['nd']).set_index('nd'); B.index = B.index.normalize(); G0 = B.gex0.dropna()
GA = pd.read_csv('/home/claude/wt_main/live_data/gex/QQQ.csv', parse_dates=['date']).set_index('date').net_gex.sort_index(); GA.index = GA.index.normalize(); GA = GA.shift(1)
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(C), bool)
for j in order:
    e = C.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.exit.values[j]); took[j] = True
C['TOOK'] = took
C['g0'] = C.day.map(G0); C['ga'] = C.day.map(GA)
print(f'906d: {len(C):,} candidates, taken {int(C.TOOK.sum()):,}; QQQ 0DTE read on {C.g0.notna().mean():.0%} of candidates (short gamma on {(C.g0 < 0).mean():.0%}), all-expiry read on {C.ga.notna().mean():.0%}')
for lab, m in (('taken 15m', C.TOOK & ~C.h1), ('taken 1h', C.TOOK & C.h1)):
    X = C[m]
    for src in ('g0', 'ga'):
        a, b = X[X[src] < 0].ret, X[X[src] >= 0].ret
        print(f'  {lab} {src}: short gamma n {len(a)} {a.mean():+.2%} | long gamma n {len(b)} {b.mean():+.2%}')
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:34s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
def era_stats(r):
    out = []
    for e, (a, b) in E3:
        rr = r[(r.index.year >= a) & (r.index.year <= b)]; c = mstats(rr); out.append(f"{e} Sh {c[0]:.2f} DD {c[2]:.1%}")
    return ' | '.join(out)
base, nb = book(); print('\nSIZE GATE (6 slots, ratio order; long-gamma-session trades at 0.5x)'); print(fmt('LIVE', base, nb) + ' || ' + era_stats(base))
for gl, src in (('G1/G2 QQQ 0DTE', 'g0'), ('G3/G4 QQQ all-expiry', 'ga')):
    for nm, mask in (('15m track', ~C.h1.values), ('both tracks', np.ones(len(C), bool))):
        w = np.where(mask & (C[src] >= 0).values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd)
        print(fmt(f'{gl}, {nm}', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'} || " + era_stats(r))
