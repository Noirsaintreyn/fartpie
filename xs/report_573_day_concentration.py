"""Nov 30 2026 (Rey: big moves concentrate in DAYS not stocks - can we find those days; high-vol or above-vector stocks?): (A) how concentrated are vector-flip profits in days vs names, (B) can a pre-declared set of known-at-entry market/day measures pick the good days, (C) stock-level: high ATRP and stock-vs-vector state.
A: share of total flip return from the best 5% of entry days vs the best 5% of names (same count of groups drawn by profit) AND adjusted R2 of return on day dummies vs name dummies, with a shuffled-day control (permute day labels, same group sizes).
B declared day measures (all lagged: value at the prior close of the flip day): breadth (share of 1,656 names above their own vector or MA, market_state), VIX level, VIX 5d change, HY OAS 5d change, index drawdown, flips-that-day count (known at the flip close). Top vs bottom tercile (cuts frozen on 2019-21), date-clustered OLS on the flip's net return (small: 5/95 winsorized). 6 measures x 2 books = 12, Bonferroni |t|>=2.6 in test, same sign train, 2022-23, 2024-26.
C: ATRP top vs bottom tercile (small flip_history ATRP; large from b302 'rngatr' not ATRP - use 20d range proxy) as descriptive."""
import sys, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
S = R.S + 'ext/'; M = pd.read_pickle(S + 'market_state.pkl'); FR = pd.read_pickle(S + 'fred.pkl'); FR['date'] = pd.to_datetime(FR.date); FR = FR.set_index('date')
def dayvars(d):
    idx = pd.DatetimeIndex(sorted(set(d)))
    mk = M.reindex(M.index.union(idx)).ffill().reindex(idx).shift(1); fr = FR.reindex(FR.index.union(idx)).ffill().reindex(idx)
    X = pd.DataFrame({'breadth': mk.breadth, 'idx_dd': mk.idx_dd, 'vix': fr.VIX.shift(1), 'vix5': (fr.VIX - fr.VIX.shift(5)).shift(1), 'hy5': (fr.HY_OAS - fr.HY_OAS.shift(5)).shift(1)}, index=idx); return X
def load():
    F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['day'] = F.d.dt.normalize(); F = F[['tk', 'day', 'y', 'ATRP']]
    B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B['ATRP'] = B.rngatr; B = B[['tk', 'day', 'y', 'ATRP']]
    return {'SMALL sub-$5 (flip_history)': F, 'LARGE 54 (b302 15m)': B}
def r2(y, g):
    d = pd.get_dummies(g, drop_first=True).astype(float); d['c'] = 1.0; f = sm.OLS(y.values, d.values).fit(); k = d.shape[1] - 1; n = len(y); return 1 - (1 - f.rsquared) * (n - 1) / (n - k - 1)
rng = np.random.default_rng(7)
for nm, D in load().items():
    D = D.dropna(subset=['y']).reset_index(drop=True); D['era'] = R.eraof(D.day); tot = D.y.sum(); print(f'\n===== {nm}: flips {len(D)}, days {D.day.nunique()}, names {D.tk.nunique()}, mean {D.y.mean()*100:+.2f}%')
    for gcol in ('day', 'tk'):
        s = D.groupby(gcol).y.sum().sort_values(ascending=False); k = max(1, int(round(.05 * len(s)))); pos = s[s > 0].sum()
        print(f'  best 5% of {gcol}s ({k}) hold {s.iloc[:k].sum() / tot * 100:.0f}% of total net return ({s.iloc[:k].sum() / pos * 100:.0f}% of gross positive)')
    # R2 with controls (restrict to groups with >=2 flips)
    for gcol in ('day', 'tk'):
        g = D.groupby(gcol).y.transform('size') >= 2; Dg = D[g]; ra = r2(Dg.y, Dg[gcol]); perm = np.mean([r2(Dg.y, pd.Series(rng.permutation(Dg[gcol].values), index=Dg.index)) for _ in range(5)])
        print(f'  adj R2 of return on {gcol} dummies {ra:.3f} (n {len(Dg)}, groups {Dg[gcol].nunique()}); shuffled-label control {perm:.3f}')
    X = dayvars(D.day); D = D.join(X, on='day'); D['nfl'] = D.groupby('day').y.transform('size'); tr = D.era == '2019-21'
    print('  -- day measures, top minus bottom tercile (cuts frozen on 2019-21), pp of net return per flip; (clustered t)')
    res = []
    for c in ['breadth', 'vix', 'vix5', 'hy5', 'idx_dd', 'nfl', 'ATRP']:
        v = D[c]; lo, hi = v[tr].quantile([1 / 3, 2 / 3]); out = f'   {c:<8}'; rr = {}
        for per, sel in (('train', tr), ('test', ~tr), ('2018', D.era == '2018'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
            g = D[sel & ((v <= lo) | (v >= hi)) & v.notna()]; 
            if len(g) < 60 or (g[c] >= hi).sum() < 20 or (g[c] <= lo).sum() < 20: out += f'| {per}: n/a '; continue
            f = sm.OLS(g.y, sm.add_constant((g[c] >= hi).astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1]); out += f'| {per}: n{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f} '
        print(out); res.append((c, rr))
    for c, rr in res:
        te = rr.get('test')
        if te and abs(te[1]) >= 2.6 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '2022-23', '2024-26')): print(f'   >> ADMIT {c} test t {te[1]:+.1f}')
