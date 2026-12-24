"""868: universe vs sector vs stock regime grades: flip level by year, then the book (740 verdict) skipping the bottom-tercile grade (IDEOLOGY 868)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
OUT = pickle.load(open('/home/claude/data867/grades868.pkl', 'rb')); G = ['U', 'S', 'K', 'S_ETF', 'K_RET']
LAB = {'U': 'universe (current)', 'S': 'sector flips', 'K': 'stock flips', 'S_ETF': 'sector ETF days', 'K_RET': 'stock days'}
def trail_pct(F, col):
    o = np.argsort(F.t.values, kind='stable'); t = F.t.values[o]; v = F[col].values[o]; out = np.full(len(F), np.nan)
    for j in range(len(o)):
        lo = np.searchsorted(t, t[j] - np.timedelta64(365, 'D')); h = v[lo:j]; h = h[np.isfinite(h)]
        if len(h) >= 200 and np.isfinite(v[j]): out[o[j]] = (h < v[j]).mean()
    return out
for k, F in OUT.items():
    if F.U.notna().sum() < 300: continue
    val = 'ret' if k == 'book' else 'net'; F['yr'] = F.t.dt.year; F = F[F.U.notna()]
    print(f"\n== {F.name.iloc[0]}: {len(F):,} trades graded, {F.yr.min()}-{F.yr.max()}")
    for g in G:
        x = F[F[g].notna()]; rho = spearmanr(x[g], x[val])[0]; yrs = sorted(x.yr.unique())
        rh = [spearmanr(x[x.yr == y][g], x[x.yr == y][val])[0] for y in yrs]
        x = x.assign(q=x.groupby('yr')[g].transform(lambda s: pd.qcut(s.rank(method='first'), 3, labels=False)))
        top, bot = x[x.q == 2].groupby('yr')[val].mean(), x[x.q == 0].groupby('yr')[val].mean()
        print(f"   {LAB[g]:20s} rho {rho:+.3f} (positive in {sum(r > 0 for r in rh)}/{len(rh)} years) | top third {x[x.q == 2][val].mean():+.2%} vs bottom {x[x.q == 0][val].mean():+.2%}, top > bottom {sum(top.get(y, -9) > bot.get(y, 9) for y in yrs)}/{len(yrs)} | "
              + ' '.join(f"{y} {top.get(y, np.nan) - bot.get(y, np.nan):+.2%}" for y in yrs))
    if k == 'book':
        src = open('xs/report_851_book.py').read()
        C = F.copy(); C['entry'] = C.t
        ns = {'C': C, 'bd': pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())}; exec("import numpy as np, pandas as pd\nfrom report_740_afml_lc import verdict, ec, E3\nfrom report_718_intraday_learner import mstats\n" + src[src.index('def book('):src.index('def fmt(')] + src[src.index('def fmt('):src.index('CONF = ')], ns)
        book, fmt, verdict = ns['book'], ns['fmt'], ns['verdict']; bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
        base, n0 = book(C); print('\n   BOOK (live rules, graded candidates only):'); print(fmt('base', base, n0))
        for g in G:
            p = trail_pct(C, g); keep = ~(p < 1 / 3)
            r, n = book(C[keep]); ok, ne, pv = verdict(r, base, bd); print(fmt(f'skip bottom-third {LAB[g]}', r, n) + f" | eras {ne}/3 P {pv:.0%} -> {'PASS' if ok else 'fail'}")
