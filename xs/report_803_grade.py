"""803: do TLT-quiet / other-side-quiet improve the 4-pt large-cap grade? 775's join rule. Declared in IDEOLOGY.md before results."""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
S = pd.read_pickle('/home/claude/data772/s776.pkl'); C = pd.read_pickle('/home/claude/data772/c801.pkl'); F = pd.read_pickle('/home/claude/data772/f782.pkl')
C['h1'] = F.h1.values; C['QUIET'] = ~(((C.OUT >= .2 - 1e-9) | (C.IN >= .2 - 1e-9)).fillna(False)); C['TQ'] = C.TLT == 'TLT_FLAT'
S = S.merge(C[['tk', 'entry', 'h1', 'QUIET', 'TQ']], on=['tk', 'entry', 'h1']); assert len(S) == 3751
y = S.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
def split(g, cut, m=None):
    s = S if m is None else S[m]; return s[g > cut].ret.mean() - s[g <= cut].ret.mean() if m is None else s[g[m] > cut].ret.mean() - s[g[m] <= cut].ret.mean()
G4 = S.GRADE
base = [split(G4, 1)] + [split(G4, 1, y.between(a, b)) for _, a, b in ERAS]
print('4-pt grade 0-1 vs 2-4 split: all {:+.2f}pp | '.format(base[0] * 100) + ' | '.join(f"{e} {v*100:+.2f}pp" for (e, _, _), v in zip(ERAS, base[1:])))
def ic(g, m): return spearmanr(g[m], S.ret[m]).correlation
print('4-pt rank IC: all {:+.3f} | '.format(ic(G4, S.ret.notna())) + ' | '.join(f"{e} {ic(G4, y.between(a, b)):+.3f}" for e, a, b in ERAS))
def table(g, nm, lv):
    print(f"  {nm} by level: " + ' | '.join(f"{k}: {S[g == k].ret.mean()*100:+.2f}% w{(S[g == k].ret > 0).mean():.0%} n{int((g == k).sum())}" for k in range(lv + 1)))
table(G4, '4-pt', 4)
for col in ('TQ', 'QUIET'):
    print(f"\n== {col} ==")
    on, off = S[col], ~S[col]; cells = []; signs = []; strict_ok = True; bad_ok = True
    for e, a, b in ERAS:
        m = y.between(a, b); n_on, n_off = (on & m).sum(), (off & m).sum(); d = S[on & m].ret.mean() - S[off & m].ret.mean()
        contrast = n_on >= 100 and n_off >= 100; cells.append(f"{e} {d*100:+.2f}pp (on {n_on} / off {n_off}{'' if contrast else ', no contrast'})")
        if contrast:
            good = d >= .0015; signs.append(good)
            if not good: strict_ok = False
            if not good and e != '22-23': bad_ok = False
    part1 = strict_ok and len(signs) >= 2 and sum(signs) >= 2; part1_bad = bad_ok and sum(signs) >= 2
    print('  on-minus-off: ' + ' | '.join(cells) + f" -> part 1 {'ok' if part1 else 'FAIL'} (with bad-year allowance: {'ok' if part1_bad else 'FAIL'})")
    G5 = G4 + S[col].astype(int); sp = [split(G5, 2)] + [split(G5, 2, y.between(a, b)) for _, a, b in ERAS]
    better = [s > b for s, b in zip(sp, base)]; part2 = better[0] and sum(better[1:]) >= 2
    print('  5-pt 0-2 vs 3-5 split: all {:+.2f}pp | '.format(sp[0] * 100) + ' | '.join(f"{e} {v*100:+.2f}pp" for (e, _, _), v in zip(ERAS, sp[1:])) + f" -> part 2 {'ok' if part2 else 'FAIL'} (beats 4-pt in all: {better[0]}, eras {sum(better[1:])}/3)")
    print('  5-pt rank IC: all {:+.3f} | '.format(ic(G5, S.ret.notna())) + ' | '.join(f"{e} {ic(G5, y.between(a, b)):+.3f}" for e, a, b in ERAS))
    table(G5, '5-pt', 5)
    print(f"  JOINS (775 rule): {'YES' if part1 and part2 else 'NO'} | with bad-year allowance: {'YES' if part1_bad and part2 else 'NO'}")
G6 = G4 + S.TQ.astype(int) + S.QUIET.astype(int)
sp6 = [split(G6, 3)] + [split(G6, 3, y.between(a, b)) for _, a, b in ERAS]
print('\n(info) 6-pt (both) 0-3 vs 4-6 split: all {:+.2f}pp | '.format(sp6[0] * 100) + ' | '.join(f"{e} {v*100:+.2f}pp" for (e, _, _), v in zip(ERAS, sp6[1:])))
print('  6-pt rank IC: all {:+.3f} | '.format(ic(G6, S.ret.notna())) + ' | '.join(f"{e} {ic(G6, y.between(a, b)):+.3f}" for e, a, b in ERAS))
table(G6, '6-pt', 6)
