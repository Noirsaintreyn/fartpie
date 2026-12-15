"""Report 738 (IDEOLOGY 738): higher-timeframe vector alignment as fixed filters / lens-count fill order, books per timeframe. Needs scratch a720.pkl, s736.pkl."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_718_intraday_learner import mstats, book
from report_736_vector_stories import LENS
E = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
def ec(r, a, b): x = r[(r.index.year >= a) & (r.index.year <= b)]; return mstats(x)[1] if len(x) > 20 else np.nan
def bootp(a, b, bd, n=2000):
    mon = bd.to_period('M'); bl = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7)
    return np.mean([mstats(a.values[ix])[0] > mstats(b.values[ix])[0] for ix in (np.concatenate([bl[k] for k in g.integers(0, len(bl), len(bl))]) for _ in range(n))])
if __name__ == '__main__':
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit)
    ST = pd.read_pickle(SP + 's736.pkl'); A = A.merge(ST.drop_duplicates(['tk', 't']), on=['tk', 't'], how='inner')
    A['N'] = sum((A[l + '_S'] == 1).astype(int) for l in LENS); A['run'] = A.groupby('tf').net.transform(lambda x: (x >= x.quantile(.9)).astype(float))
    RULES = {'15m': {'UP2': (A.RTH1H_S == 1) & (A.RTH4H_S == 1), 'UP3': (A.RTH1H_S == 1) & (A.RTH4H_S == 1) & (A.D_S == 1)},
             '1h': {'UP1': A.RTH4H_S == 1, 'UP2': (A.RTH4H_S == 1) & (A.D_S == 1)}, '4h': {'UP1': A.D_S == 1}}
    for tf, rules in RULES.items():
        S = A[A.tf == tf].copy(); S['k'] = 0.0; bd = pd.bdate_range(S.t.min().normalize(), S.exit.max().normalize())
        print(f"\n738 {tf}: {len(S)} long flips {S.t.min():%Y-%m} -> {S.t.max():%Y-%m}")
        for nm, m in rules.items():
            m = m.loc[S.index]; print(f"  per trade {nm} share {m.mean():.0%}: mean net {S[m].net.mean():+.2%} vs not {S[~m].net.mean():+.2%}; runners {S[m].run.mean():.0%} vs {S[~m].run.mean():.0%} | " +
                                      ' '.join(f"{e} {S[m & S.t.dt.year.between(a, b)].net.mean():+.2%}/{S[~m & S.t.dt.year.between(a, b)].net.mean():+.2%}" for e, (a, b) in E))
        print('  per trade by lens count N: ' + ' '.join(f"{n}:{g.net.mean():+.2%}(n{len(g)})" for n, g in S.groupby('N')))
        ra, na = book(S, 'k', bd, np.random.default_rng(1)); ca = mstats(ra)
        print(f"  ALL      trades {na:5d} | CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%} | " + ' '.join(f"{e} {ec(ra, a, b):+.1%}" for e, (a, b) in E))
        V = {k: (S[v.loc[S.index]], 'k', np.random.default_rng(1)) for k, v in rules.items()}
        V['ORD_N'] = (S.assign(k=S.N + np.random.default_rng(1).random(len(S)) * .01), 'k', None)
        for nm, (Dd, col, rng) in V.items():
            r, n = book(Dd, col, bd, rng); c = mstats(r)
            ne = sum(ec(r, a, b) >= ec(ra, a, b) for _, (a, b) in E[1:]); p = bootp(r, ra, bd); ok = c[0] > ca[0] and c[2] >= ca[2] and ne >= 2 and p >= .8
            print(f"  {nm:8s} trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E) + f" | eras >= {ne}/3, P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)
