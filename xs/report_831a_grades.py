"""831 A: run forecast as a grade point - sub-$5 scorecard (A1) and the large-cap flip grade (A2)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_830_sub1.py').read(); exec(src[:src.index("print(f\"all sub-$5")])          # F with P (run forecast) on all sub-$5 daily flips
pm = pd.Series(F.P.values, index=F.t).sort_index().rolling('365D', min_periods=100).quantile(.6).shift(1); pm = pm[~pm.index.duplicated(keep='last')]
F['FLAG'] = F.P >= F.t.map(pm)
G = F[(F.dv >= 5e5) & F.P.notna() & F.t.map(pm).notna()].copy(); G['era'] = np.where(G.t.dt.year <= 2023, '22-23', '24-26'); G = G[G.t.dt.year >= 2022]
cut = G.ATRP.quantile(2 / 3); G['HI'] = G.ATRP >= cut
print(f"A1 sub-$5 ($vol >= 500k, 2022+): {len(G)} flips, flagged {G.FLAG.mean():.0%}; ATRP top-third cut {cut:.1%}")
ok = True
for hi in (True, False):
    for e in ('22-23', '24-26'):
        Z = G[(G.HI == hi) & (G.era == e)]; a, b = Z[Z.FLAG], Z[~Z.FLAG]
        r30 = ((a.RUN >= .3).mean(), (b.RUN >= .3).mean()); r100 = ((a.RUN >= 1).mean(), (b.RUN >= 1).mean()); r10 = ((a.RUN >= .1).mean(), (b.RUN >= .1).mean())
        good = r30[0] > r30[1] and r100[0] > r100[1]; ok &= good
        print(f"  ATRP {'top third' if hi else 'rest     '} {e}: flagged n {len(a):3d} vs {len(b):3d} | +10% {r10[0]:.0%} vs {r10[1]:.0%} | +30% {r30[0]:.0%} vs {r30[1]:.0%} | +100% {r100[0]:.0%} vs {r100[1]:.0%} | mean trade {a.ret.mean():+.0%} vs {b.ret.mean():+.0%} {'ok' if good else 'NO'}")
print(f"  A1 -> {'ADD +1 point' if ok else 'do not add'}")
# ---- A2 large-cap flip grade
s812 = open('xs/report_812b_flipgrade.py').read(); exec(s812[:s812.index('def spread')])
M = pd.read_pickle('/home/claude/data808/r828.pkl')['M0 12m monthly']; C0 = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True); C0['RP'] = M.values
rp = pd.Series(C0.RP.values, index=C0.entry).sort_index().rolling('365D', min_periods=300).quantile(.6).shift(1); rp = rp[~rp.index.duplicated(keep='last')]
C0['RUNTOP'] = (C0.RP >= C0.entry.map(rp)).astype(float).where(C0.RP.notna() & C0.entry.map(rp).notna())
S = S.merge(C0[['tk', 'entry', 'h1', 'RUNTOP']].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left')
FG5 = S.FG + (S['F3 Gann swing up'] == 1).astype(float); FG6 = FG5 + S.RUNTOP
print(f"\nA2 large-cap flip grade (taken trades {len(S)}, with RUNTOP {S.RUNTOP.notna().mean():.0%}):")
res = {}
for e, a, b in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
    m = S.entry.dt.year.between(a, b) & S.RUNTOP.notna()
    s5 = S[m & (FG5 >= 4)].ret.mean() - S[m & (FG5 <= 1)].ret.mean(); s6 = S[m & (FG6 >= 5)].ret.mean() - S[m & (FG6 <= 1)].ret.mean(); res[e] = (s5, s6)
    print(f"  {e}: current 4-5 minus 0-1 {s5 * 100:+.2f}pp | with RUNTOP 5-6 minus 0-1 {s6 * 100:+.2f}pp (n top {int((m & (FG6 >= 5)).sum())})")
ok2 = all(res[e][1] > res[e][0] for e in ('22-23', '24-26')); print(f"  A2 -> {'ADD as 6th part' if ok2 else 'do not add'}")
G.to_pickle('/home/claude/data808/r831a_sub5.pkl')
