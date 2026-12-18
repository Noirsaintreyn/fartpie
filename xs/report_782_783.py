"""782 EMA (separator + respect) and 783 AVWAP from pivots - read-outs as declared in IDEOLOGY.md"""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/f782.pkl'); R = pd.read_pickle('/home/claude/data772/resp782.pkl')
yr = C.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = pd.Series(False, index=C.index)
for j in order:
    e = C.at[j, 'entry']; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.at[j, 'exit']); took[j] = True
C['TOOK'] = took
def diff(X, m):
    out = []
    for en, a, b in ERAS:
        s = X[X.entry.dt.year.between(a, b)]; on, off = s[m.reindex(s.index)], s[~m.reindex(s.index)]
        out.append((en, on.ret.mean() - off.ret.mean(), on.ret.mean(), off.ret.mean(), len(on), len(off), (on.ret > 0).mean(), (off.ret > 0).mean()))
    return out
def show(nm, m):
    for lab, X in (('cand', C), ('taken', C[C.TOOK])):
        d = diff(X, m); print(f"  {nm:18s} {lab:5s} " + ' | '.join(f"{en} {dd*100:+.2f}pp ({a*100:+.2f} n{na} w{wa:.0%} vs {b*100:+.2f} n{nb} w{wb:.0%})" for en, dd, a, b, na, nb, wa, wb in d))
LENS = [9, 17, 20, 21, 24, 34, 45, 50, 55, 89, 100, 180, 200, 220]
print(f"782/783: {len(C)} candidate flips, {int(C.TOOK.sum())} taken by the 6-slot book\n\n782 A) flips closing ABOVE minus BELOW each 15m EMA (mean return per trade)")
tr = C[yr <= 2021]; sel = {}
for L in LENS:
    m = C[f'AB{L}'] == 1; show(f'EMA{L} above', m)
    sel[L] = tr[tr[f'AB{L}'] == 1].ret.mean() - tr[tr[f'AB{L}'] == 0].ret.mean()
print('\n  above AND rising (vs the rest):')
for L in (20, 50, 100, 200): show(f'EMA{L} above+up', (C[f'AB{L}'] == 1) & (C[f'UP{L}'] == 1))
best = max(sel, key=sel.get); print(f"\n  picked on 2019-21 candidates: EMA{best} (above minus below {sel[best]*100:+.2f}pp); ranking " + ', '.join(f"{L}:{sel[L]*100:+.2f}" for L in sorted(sel, key=sel.get, reverse=True)))
# share of flips above each EMA
print('  share of flips closing above: ' + ', '.join(f"EMA{L} {C[f'AB{L}'].mean():.0%}" for L in (9, 20, 50, 100, 200)))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:26s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print('\n  BOOKS (6 slots, ratio order)'); print(fmt('LIVE', base, nb))
def trial(nm, sk):
    r, n = book(sk.values); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}"); return ok
ok782 = trial(f'SKIP below EMA{best}', C[f'AB{best}'] == 0)
for L in (50, 200):
    if L != best: trial(f'(info) SKIP below EMA{L}', C[f'AB{L}'] == 0)
print('\n782 B) RESPECT: in a 15m bull vector, low touches the EMA after a close above it; HOLD = next 4 closes above. EMA vs the same line 0.5 ATR lower')
R['era'] = np.select([R.year.between(2019, 2021), R.year.between(2022, 2023), R.year >= 2024], ['19-21', '22-23', '24-26'], 'pre')
P = R[R.era != 'pre'].groupby(['L', 'kind', 'era']).hold.agg(['mean', 'size']).unstack(['kind', 'era'])
resp = {}
for L in LENS:
    row = []
    for en in ('19-21', '22-23', '24-26'):
        a, b = P.loc[L, ('mean', 'ema', en)], P.loc[L, ('mean', 'shift', en)]; row.append((en, a, b, int(P.loc[L, ('size', 'ema', en)])))
    resp[L] = row; print(f"  EMA{L:<4d} " + ' | '.join(f"{en} hold {a:.1%} vs shifted {b:.1%} ({(a-b)*100:+.1f}pp, n{n})" for en, a, b, n in row))
print('\n  popular vs off-round neighbour (hold-rate gap, pp) per era:')
for pop, nbs in ((20, (17, 24)), (21, (17, 24)), (50, (45, 55)), (200, (180, 220))):
    print(f"  EMA{pop} vs {nbs}: " + ' | '.join(f"{en} {(P.loc[pop, ('mean', 'ema', en)] - np.mean([P.loc[x, ('mean', 'ema', en)] for x in nbs])) * 100:+.1f}" for en in ('19-21', '22-23', '24-26')))
print('\n783 AVWAP FROM PIVOTS')
for w in (26, 130):
    av = C[f'AVH{w}']; ok = av.notna()
    show(f'above pivHi AVWAP{w}', (C.C > av) & ok)
    dl = (C.C - C[f'AVL{w}']) / C.ATR
    print(f"  distance above pivLo AVWAP{w} (ATR) -> mean return: " + ' | '.join(f"{en} " + ', '.join(f"{lab} {C[yr.between(a, b) & m].ret.mean()*100:+.2f} (n{int((yr.between(a, b) & m).sum())})" for lab, m in (('<1', dl < 1), ('1-2', dl.between(1, 2)), ('>2', dl > 2))) for en, a, b in ERAS))
    show(f'near pivLo AVWAP{w} (<1 ATR) vs far (>2)', (dl < 1).where((dl < 1) | (dl > 2)).fillna(False).astype(bool) | False)
print('  share of flips above the pivot-high AVWAP: 26 ' + f"{(C.C > C.AVH26).mean():.0%}, 130 {(C.C > C.AVH130).mean():.0%}")
ok783 = trial('SKIP below pivHi AVWAP26', (C.C <= C.AVH26) & C.AVH26.notna())
trial('(info) SKIP below pivHi AVWAP130', (C.C <= C.AVH130) & C.AVH130.notna())
json.dump(dict(best=int(best), ok782=bool(ok782), ok783=bool(ok783), sel={int(k): round(v * 100, 3) for k, v in sel.items()},
               resp={int(L): [[en, round(a, 4), round(b, 4), n] for en, a, b, n in v] for L, v in resp.items()}), open('/home/claude/data772/s782.json', 'w'))
