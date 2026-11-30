"""Nov 30 2026 (Rey: 'vector exit only, stop using arbitrary exits'): breakout tests redone with the vector's own exit ONLY. Event = fresh close above prior day / week / month high on >=1.25x or 1.5x 20d-median volume, taken only while the daily vector is bull (the vector exit is only defined then); enter next open, exit next open after the first close with vector not bull. Baseline = every other bull-state bar with the same exit (so the comparison isolates the breakout from the bull state). Control: same regression with log ATR% and same-day return, and the generic 'up >=3% on >=1.5x volume' day as competitor. Books: sub-$5 small (40bp), 54 large (4bp). Declared 6 tests/book, admit |t|>=2.7 AFTER control in test, same sign train/22-23/24-26. Winsorized mean for small."""
import sys, pickle, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
sys.path.insert(0, 'xs'); import report_569_calendar_level_breakouts as B; import report_561_anchored_vwap_flips as R
def go(name, items, cost, small):
    D, evs = B.book(items, cost, small); D = D[D.bull & D.rv.notna() & D.atrp.notna()].reset_index(drop=True); D['y'] = B.win(D.rv, small); D['la'] = np.log(D.atrp.clip(lower=1e-4)); D['upv'] = (D.ret1 >= .03) & (D.vx >= 1.5)
    print(f'\n===== {name}: bull-state bars {len(D)}, names {D.tk.nunique()}'); res = []
    for k in evs + ['upv']:
        out = f'{k:<9}'; r = {}
        for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
            g = D[sel]; m = g[k]
            if m.sum() < 20: out += f'| {per}: n={int(m.sum())} '; continue
            f0 = sm.OLS(g.y, sm.add_constant(m.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.d)[0]})
            X = sm.add_constant(pd.DataFrame({'e': m.astype(float), 'la': g.la, 'r1': g.ret1.clip(-.3, .3)})); f1 = sm.OLS(g.y, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.d)[0]})
            r[per] = (f0.params.iloc[1], f0.tvalues.iloc[1], f1.params['e'], f1.tvalues['e'])
            out += f'| {per}: n{int(m.sum()):5d} raw {f0.params.iloc[1]*100:+5.2f}pp t{f0.tvalues.iloc[1]:+4.1f} ctrl {f1.params["e"]*100:+5.2f}pp t{f1.tvalues["e"]:+4.1f} med {g.rv[m].median()*100:+5.1f}% vs {g.rv[~m].median()*100:+5.1f}% '
        print(out); res.append((k, r))
    print('  admit check (ctrl t>=2.7 in test, same sign train/22-23/24-26):')
    for k, r in res:
        te = r.get('test')
        if te is None: continue
        ok = abs(te[3]) >= 2.7 and all(p in r and np.sign(r[p][2]) == np.sign(te[2]) for p in ('train', '2022-23', '2024-26'))
        print(f'   {k:<9} ctrl test t {te[3]:+.1f} {"ADMIT" if ok else ""}')
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); go('SMALL sub-$5', list(W.items()), 0.004, True)
big = [(os.path.basename(p)[:-8], R.daily_large(os.path.basename(p)[:-8])) for p in sorted(glob.glob('data/yahoo/daily_v/*.parquet'))]; go('LARGE 54', [(a, b) for a, b in big if b is not None], 0.0004, False)
