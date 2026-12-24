"""867 part 1: sector ETF monthly excess over SPY by macro regime, 1999-2026 (IDEOLOGY 867)."""
import numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
R = pd.read_pickle('/home/claude/data867/regimes_sectors.pkl'); R = R[R.index >= '1999-01-01']
SEC = {'XLK': 'Tech', 'XLF': 'Financials', 'XLE': 'Energy', 'XLV': 'Health Care', 'XLY': 'Cons Disc', 'XLP': 'Cons Staples', 'XLI': 'Industrials', 'XLB': 'Materials', 'XLU': 'Utilities', 'XLRE': 'Real Estate', 'XLC': 'Comm Svcs'}
def nw(x):
    x = x.dropna()
    if len(x) < 12: return np.nan
    return sm.OLS(x.values, np.ones(len(x))).fit(cov_type='HAC', cov_kwds={'maxlags': 3}).tvalues[0]
OUT = []
for fw, states in (('QUAD', ['GOLDILOCKS', 'REFLATION', 'STAGFLATION', 'SLOWDOWN']), ('FED', ['HIKING', 'HOLD', 'CUTTING']), ('CURVE', ['NORMAL', 'INVERTED']), ('SLOPE', ['STEEPENING', 'FLATTENING']), ('CREDIT', ['TIGHTENING', 'WIDENING'])):
    print(f"\n==== {fw}: monthly return in excess of SPY, % (t, hit rate); [stable] = same sign in 1999-2012 and 2013-2026")
    print(f"   {'':13s}" + ''.join(f"{s:>30s}" for s in states))
    sp = '   SPY itself    ' + ''.join(f"{R[R[fw] == s].SPY.mean() * 100:+29.2f}%" for s in states) + '   (n months ' + ', '.join(f"{(R[fw] == s).sum()}" for s in states) + ')'
    print(sp)
    for e, nm in SEC.items():
        cells = []
        for s in states:
            x = (R[e] - R.SPY)[R[fw] == s].dropna() * 100
            if len(x) < 12: cells.append(f"{'n/a':>30s}"); continue
            a, b = x[x.index.year <= 2012], x[x.index.year >= 2013]; stab = len(a) >= 6 and len(b) >= 6 and np.sign(a.mean()) == np.sign(b.mean())
            t = nw(x); OUT.append(dict(fw=fw, state=s, etf=e, sector=nm, mean=x.mean(), t=t, hit=(x > 0).mean(), n=len(x), m1=a.mean(), m2=b.mean(), stable=stab,
                                       m_tr=x[x.index.year <= 2018].mean(), t_tr=nw(x[x.index.year <= 2018]), m_te=x[x.index.year >= 2019].mean(), n_te=(x.index.year >= 2019).sum()))
            cells.append(f"{x.mean():+.2f} ({t:+.1f}, {(x > 0).mean():.0%}){'*' if stab and abs(t) >= 2 else ' '}".rjust(30))
        print(f"   {nm:13s}" + ''.join(cells))
O = pd.DataFrame(OUT); O.to_pickle('/home/claude/data867/part1.pkl')
print("\n* = |t| >= 2 and the same sign in both halves.  Strongest stable cells (|t| >= 2, same sign both halves):")
for r in O[(O.t.abs() >= 2) & O.stable].sort_values('t').itertuples(): print(f"   {r.fw:6s} {r.state:11s} {r.sector:13s} {r.mean:+.2f}%/month (t {r.t:+.1f}, hit {r.hit:.0%}, n {r.n}) | 1999-2012 {r.m1:+.2f} / 2013-2026 {r.m2:+.2f} | 2019-26 {r.m_te:+.2f} (n {r.n_te})")
