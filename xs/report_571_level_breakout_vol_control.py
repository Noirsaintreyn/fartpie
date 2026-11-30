"""Nov 30 2026: volatility/momentum control for the two 569 cells that passed the declared rule (small PDH 1.25/1.5, large PWH 1.5; also PDH 1.5 large). Same events/exit as 569 (E10, net cost), date-clustered OLS of net return on event + log ATR% (14d) + same-day return + era-free, plus an ATR%-decile-matched comparison (event minus baseline mean inside each ATR% decile, averaged). Also 'any up-day close >= +3% with volume>=1.5x' as the null competitor (a generic volume up-day). Pass = event coefficient still |t|>=2.0 in test AND same sign train/22-23/24-26."""
import sys, pickle, glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
sys.path.insert(0, 'xs'); import report_569_calendar_level_breakouts as B; import report_561_anchored_vwap_flips as R
def go(name, items, cost, small, evs):
    D, _ = B.book(items, cost, small); D = D[D.r10.notna() & D.atrp.notna()].reset_index(drop=True); D['y'] = B.win(D.r10, small); D['la'] = np.log(D.atrp.clip(lower=1e-4))
    D['upv'] = (D.ret1 >= .03) & (D.vx >= 1.5); print(f'\n===== {name}: bars {len(D)}'); 
    for k in evs + ['upv']:
        out = f'{k:<9}'
        for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
            g = D[sel]; X = sm.add_constant(pd.DataFrame({'e': g[k].astype(float), 'la': g.la, 'r1': g.ret1.clip(-.3, .3)})); f = sm.OLS(g.y, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.d)[0]})
            g = g.assign(dec=pd.qcut(g.la, 10, labels=False, duplicates='drop')); dd = [(x[x[k]].y.mean() - x[~x[k]].y.mean()) for _, x in g.groupby('dec') if x[k].sum() >= 10]
            out += f'| {per}: n{int(g[k].sum()):5d} ctrl d {f.params["e"]*100:+5.2f}pp t{f.tvalues["e"]:+5.1f} decile-matched {np.mean(dd)*100:+5.2f}pp '
        print(out)
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); go('SMALL sub-$5', list(W.items()), 0.004, True, ['PDH_1.25', 'PDH_1.5', 'PWH_1.5'])
big = [(os.path.basename(p)[:-8], R.daily_large(os.path.basename(p)[:-8])) for p in sorted(glob.glob('data/yahoo/daily_v/*.parquet'))]; go('LARGE 54', [(a, b) for a, b in big if b is not None], 0.0004, False, ['PDH_1.25', 'PDH_1.5', 'PWH_1.5'])
