"""984c (declared): is the 2018/2022+ Wednesday week-extreme excess an FOMC-week effect? Reuses 984b's weekly_A. python -I."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
src = open('/home/claude/fartpie/xs/report_984b_weekday_trend_start.py').read(); exec(src.split("DATA = {}")[0])
FOMC = """2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19
2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11
2020-01-29 2020-03-03 2020-03-16 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16
2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15
2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()
DN = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
def sp(y): return np.where((y >= 2019) & (y <= 2021), 'train 19-21', np.where((y == 2018) | (y >= 2022), 'test 18+22+', 'other'))
FD = pd.to_datetime(FOMC); FW = {(d - pd.Timedelta(days=d.weekday())): d.weekday() for d in FD}     # week key -> decision weekday
DATA = {}
for s in ('IDX_NDX', 'IDX_GSPC', 'IDX_DJI', 'IDX_RUT'): DATA[(s, 'index')] = load(f'/home/claude/data983/raw/{s}_1d.json')
for tk in open('/home/claude/data980/names.txt').read().split():
    if tk not in ('SPY', 'QQQ', 'IWM', 'DIA'): DATA[(tk, 'stocks')] = load(f'/home/claude/data980/raw/{tk}_1d.json')
DATA[('NQ', 'NQ futures')] = nq()
A = pd.DataFrame([r for (s, u), d in DATA.items() for r in weekly_A(s, u, d)]); A['split'] = sp(A.yr)
A['fomc'] = A.t.map(lambda w: w in FW); A['fday'] = A.t.map(lambda w: FW.get(w, -1))
def ex(G, k=2):
    act = (G.day == k).mean(); nul = G[f'n{k}'].mean(); se = np.sqrt(nul * (1 - nul) / max(len(G), 1)); return act, nul, (act - nul) / se if len(G) else np.nan
print("984c FOMC CHECK: Wednesday share of week trend-starts (low of up weeks / high of down weeks), actual vs exact shuffle null, 2018-2026")
res = {}
for uni, U in A[A.yr >= 2018].groupby('uni', sort=False):
    print(f"\n=== {uni} ===")
    for spl in ('train 19-21', 'test 18+22+'):
        for fo in (True, False):
            G = U[(U.split == spl) & (U.fomc == fo)]; a, n, z = ex(G); res[(uni, spl, fo)] = z
            line = f"  [{spl}] {'FOMC weeks    ' if fo else 'non-FOMC weeks'} n {len(G):5d}: Wed {a:.1%} vs null {n:.1%} ({z:+.1f}z)"
            if fo:
                dd = G[G.fday == 2]; hit = (dd.day == 2).mean(); nn = dd.n2.mean()
                line += f" | when the decision is Wed (n {len(dd)}): extreme on decision day {hit:.1%} vs null {nn:.1%}; Thu {(dd.day == 3).mean():.1%} vs {dd.n3.mean():.1%}"
            print(line)
    print("  all days, test years, FOMC vs non-FOMC (actual-null, pts): " + ' | '.join(f"{DN[k]} {100 * (ex(U[(U.split == 'test 18+22+') & U.fomc], k)[0] - ex(U[(U.split == 'test 18+22+') & U.fomc], k)[1]):+.1f} / {100 * (ex(U[(U.split == 'test 18+22+') & ~U.fomc], k)[0] - ex(U[(U.split == 'test 18+22+') & ~U.fomc], k)[1]):+.1f}" for k in range(5)))
print("\nWednesday excess by era (actual-null, z):")
eras = [(1970, 1999, 'pre-2000'), (2000, 2009, '2000-09'), (2010, 2017, '2010-17'), (2018, 2018, '2018'), (2019, 2021, '2019-21'), (2022, 2022, '2022'), (2023, 2024, '2023-24'), (2025, 2026, '2025-26')]
for uni, U in A.groupby('uni', sort=False):
    print(f"  {uni}: " + ' ; '.join(f"{nm} {100 * (ex(G)[0] - ex(G)[1]):+.1f}pt ({ex(G)[2]:+.1f}z, n {len(G)})" for a_, b_, nm in eras for G in [U[(U.yr >= a_) & (U.yr <= b_)]] if len(G) >= 40))
ok = all(abs(res[(u, 'test 18+22+', False)]) < 2 for u in ('index', 'stocks')) and all(res[(u, 'test 18+22+', True)] > res[(u, 'test 18+22+', False)] for u in ('index', 'stocks'))
print("PASS (FOMC explains it):", 'YES' if ok else 'NO')
