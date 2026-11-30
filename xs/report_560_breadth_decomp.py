"""Nov 30 2026 (Rey): why do flips do better when breadth is LOW (559 M2 on large caps, 332 breadth washout)? Is it participation, or just 'the market was down / oversold / high vol'?
Hypothesis (from Daniel-Moskowitz turning-point rebounds): low breadth = washed-out tape; an up-flip then is a high-beta rebound. If so, the breadth effect should vanish once index drawdown, 10d index return,
VIX level, stock's own prior 20d return and beta are controlled. If it survives, it is a real participation effect.
NOTE: the DIRECTION (low breadth better) was read off the large-cap data in 332/559, so large-cap is a discovery book here; the sub-$5 book was not used to pick it and is the clean holdout for direction.
Declared: breadth lagged 1 day (market_state.breadth); controls lagged: idx_dd, 10d index change, VIX, stock mom20 (b302), beta (b302; small book: ATRP). Spec A: y ~ breadth_z. Spec B: + controls (all z-scored on train 2019-21).
Washout dummy: breadth < train 20th percentile. Day-clustered OLS (same-day flips are correlated). Eras 2019-21 | 2022-23 | 2024-26. Trials: breadth coef in A and B x 2 books x (full, test) = 8; washout dummy 4. Bonferroni .004.
Outcomes: L ret, hit; S wins-mean r, r50."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
MS = pickle.load(open(S + 'ext/market_state.pkl', 'rb')); MS.index = pd.to_datetime(MS.index); MS = MS.sort_index()
FR = pickle.load(open(S + 'ext/fred.pkl', 'rb')); FR['date'] = pd.to_datetime(FR.date); FR = FR.set_index('date').sort_index().ffill()
MS['idx10'] = MS.idx.diff(10); MS['VIX'] = FR.VIX.reindex(MS.index, method='ffill')
LAG = MS[['breadth', 'idx_dd', 'idx10', 'VIX']].astype(float).shift(1)   # value as of prior session
def attach(df, dcol):
    d = pd.to_datetime(df[dcol]).dt.normalize(); ix = LAG.index.searchsorted(d.values, side='left'); ix = np.clip(ix, 0, len(LAG) - 1)
    # LAG is already shifted by 1 row; searchsorted left on date gives the row for that date (or next), shifted value = prior session
    return pd.concat([df.reset_index(drop=True), LAG.iloc[ix].reset_index(drop=True)], axis=1)
def era(d): y = pd.to_datetime(d).dt.year; return np.select([y <= 2021, y <= 2023], ['2019-21', '2022-23'], '2024-26')
def ols(D, y, xs, cl):
    D = D.dropna(subset=[y] + xs); X = sm.add_constant(D[xs]); m = sm.OLS(D[y], X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D[cl])[0]})
    return m, len(D)
def run(name, D, y, ctrls, dcol):
    D = D.copy(); D['era'] = era(D[dcol]); D['day'] = pd.to_datetime(D[dcol]).dt.normalize(); tr = D[D.era == '2019-21']
    zc = ['breadth'] + ctrls
    for c in zc: D[c + '_z'] = (D[c] - tr[c].mean()) / tr[c].std()
    D['wash'] = (D.breadth < tr.breadth.quantile(.2)).astype(float); thr = tr.breadth.quantile(.2)
    print(f'\n===== {name} outcome {y}: n={len(D)}; washout = breadth < {thr:.3f} (train 20th pct); corr(breadth, idx_dd)={D.breadth.corr(D.idx_dd):+.2f}, corr(breadth, VIX)={D.breadth.corr(D.VIX):+.2f}')
    for per, sel in (('ALL', D.era == D.era), ('train 2019-21', D.era == '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26'), ('test 2022+', D.era != '2019-21')):
        g = D[sel]
        if len(g) < 60: continue
        a, n = ols(g, y, ['breadth_z'], 'day'); b, _ = ols(g, y, [c + '_z' for c in zc], 'day'); w, _ = ols(g, y, ['wash'], 'day')
        print(f'  {per:<14} n={n:5d} | A breadth_z {a.params["breadth_z"]:+.4f} (t {a.tvalues["breadth_z"]:+.1f}) | B breadth_z {b.params["breadth_z"]:+.4f} (t {b.tvalues["breadth_z"]:+.1f}) '
              f'| washout dummy {w.params["wash"]:+.4f} (t {w.tvalues["wash"]:+.1f}) | B controls t: ' + ' '.join(f'{c} {b.tvalues[c + "_z"]:+.1f}' for c in ctrls))
    g = D.copy(); g['q'] = pd.qcut(g.breadth, 5, labels=False, duplicates='drop')
    print('  by breadth quintile (1=lowest) mean ' + y + ' | test 2022+ only:')
    t = g[g.era != '2019-21']; print('   ' + ' '.join(f'Q{int(k) + 1}: {v.mean():+.4f} (n{len(v)})' for k, v in t.groupby('q')[y]))
    t = g[g.era == '2019-21']; print('   train ' + ' '.join(f'Q{int(k) + 1}: {v.mean():+.4f} (n{len(v)})' for k, v in t.groupby('q')[y]))
    # does breadth survive after removing the part explained by market drawdown + vol?  residualise breadth on idx_dd, VIX, idx10 (train fit) and test the residual
    D = D.astype({c: float for c in ['breadth', 'idx_dd', 'VIX', 'idx10', y]}); Dz = D.dropna(subset=['breadth', 'idx_dd', 'VIX', 'idx10', y]); trz = Dz[Dz.era == '2019-21']
    Xc = sm.add_constant(trz[['idx_dd', 'VIX', 'idx10']]); rm = sm.OLS(trz.breadth, Xc).fit(); Dz = Dz.copy(); Dz['bres'] = Dz.breadth - rm.predict(sm.add_constant(Dz[['idx_dd', 'VIX', 'idx10']]))
    Dz['bres_z'] = Dz.bres / Dz[Dz.era == '2019-21'].bres.std(); print(f'  breadth residual (orthogonal to drawdown/VIX/10d move; R2 of breadth on those = {rm.rsquared:.2f}):')
    for per, sel in (('train 2019-21', Dz.era == '2019-21'), ('test 2022+', Dz.era != '2019-21')):
        m, n = ols(Dz[sel], y, ['bres_z'], 'day'); print(f'    {per:<14} n={n:5d} bres_z {m.params["bres_z"]:+.4f} (t {m.tvalues["bres_z"]:+.1f})')
if __name__ == '__main__':
    B = pd.read_parquet(S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['d'] = B.entry.dt.normalize(); B['hit'] = (B.ret > 0).astype(float)
    B = attach(B[['tk', 'd', 'ret', 'hit', 'mom20', 'beta']], 'd'); B = B.drop(columns=['breadth'], errors='ignore') if False else B
    run('LARGE-cap flips', B, 'ret', ['idx_dd', 'idx10', 'VIX', 'mom20', 'beta'], 'd'); run('LARGE-cap flips', B, 'hit', ['idx_dd', 'idx10', 'VIX', 'mom20', 'beta'], 'd')
    F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['rw'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['r50'] = (F.PEAK >= .5).astype(float)
    F = attach(F[['tk', 'd', 'rw', 'r50', 'ATRP', 'px']], 'd'); F['dummy'] = 0.0
    run('SMALL sub-$5 flips', F, 'rw', ['idx_dd', 'idx10', 'VIX', 'ATRP'], 'd'); run('SMALL sub-$5 flips', F, 'r50', ['idx_dd', 'idx10', 'VIX', 'ATRP'], 'd')
