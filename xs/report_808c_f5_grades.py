"""808c: F5 (4h fake breakdown, fixed bars) through the 812 market-grade join rule (775 verbatim) and the 812b flip-grade rule."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_812b_flipgrade.py').read(); exec(src[:src.index('def spread')])
ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)); c = 'F5 4h fake breakdown'
S = S.dropna(subset=[c]); y = S.entry.dt.year; on = S[c] == 1; g4 = S.GRADE; g5 = g4 + on.astype(int)
d = {}; okp1 = []
for e, a, b in ERAS:
    m = y.between(a, b); n1, n0 = (m & on).sum(), (m & ~on).sum()
    d[e] = (S[m & on].ret.mean() - S[m & ~on].ret.mean()) if min(n1, n0) >= 100 else np.nan
okc = [e for e in d if d[e] == d[e]]; sg = np.sign(np.nansum(list(d.values())))
p1 = len(okc) >= 2 and all(np.sign(d[e]) == sg and abs(d[e]) >= .0015 for e in okc)
spl = lambda m, g, hi, lo: S[m & (g >= hi)].ret.mean() - S[m & (g <= lo)].ret.mean()
allm = y > 0; s5, s4 = spl(allm, g5, 3, 2), spl(allm, g4, 2, 1); era5 = [spl(y.between(a, b), g5, 3, 2) for _, a, b in ERAS]; era4 = [spl(y.between(a, b), g4, 2, 1) for _, a, b in ERAS]
p2 = s5 > s4 and sum(x > z for x, z in zip(era5, era4)) >= 2
print(f"812 rule, {c} (fixed): on {on.mean():.0%} | on-off " + ' | '.join(f"{e} {d[e]*100:+.2f}" for e in d) + f" -> p1 {'ok' if p1 else 'FAIL'} | 5-pt split all {s5*100:+.2f} vs 4-pt {s4*100:+.2f}; eras "
      + ' '.join(f"{x*100:+.2f}/{z*100:+.2f}" for x, z in zip(era5, era4)) + f" -> p2 {'ok' if p2 else 'FAIL'} | JOINS {'YES' if p1 and p2 else 'no'}")
def spread(X, g, hi, lo, a, b):
    m = X.entry.dt.year.between(a, b); return X[m & (g >= hi)].ret.mean() - X[m & (g <= lo)].ret.mean()
for nm, X in (('CANDIDATES', C), ('TAKEN', S)):
    g5f = X.FG + (X[c] == 1).astype(float); sp = [spread(X, g5f, 4, 1, a, b) for _, a, b in ERAS]; base = [spread(X, X.FG, 3, 1, a, b) for _, a, b in ERAS]
    print(f"812b rule {nm}: FG " + ' | '.join(f"{v*100:+.2f}" for v in base) + " -> FG5 " + ' | '.join(f"{v*100:+.2f}" for v in sp) + f" -> {'BETTER' if sp[1] > base[1] and sp[2] > base[2] else 'not better'}")
