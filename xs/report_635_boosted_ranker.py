"""Report 635 (Dec 4 2026, Rey: 'does xgboost/catboost improve the model or ranking flips ... feeding it all the excess edge we know'). DECLARED BEFORE RESULTS.
Question: does a gradient-boosted ranker, fed every validated/lead feature we have, rank flips better than the simple tag-count grade? Books: LARGE-15m, LARGE-1h (wide_T, S&P ratio>=1.5, 23 theta names). Target y = net return (winsorized 1/99 for fitting). Split: TRAIN 2019-21, TEST 2018 + 2022+ (not used for any choice). No tuning: params fixed a priori (shallow, heavily regularized).
Features (all prior-close/PIT): options: gex_r, charm_r, pcv_r, totv_r, term, skew_xs, skew_own, zpcv, zsk, own 252d ranks of vanna, vega, dex, short_share, pc_oi, iv30; price: 20d drawdown, 5d return, 20d ATR%, prior-day return, SPY 5d return, SPY 20d drawdown; flip: opt ratio (wide_T), liq, entry minute, weekday; events: insider sell cluster, insider buy, earnings-history reaction mean (hx), EARNUP20 flag.
Models: CatBoost (depth 3, 300 it, lr .03, l2 10), LightGBM (leaves 4, min leaf 100, 300 it, lr .03, subsample .7), ridge on standardized features, BASELINE grade = count of the declared bad flags TINV+HOT+XSKEWHI+CHMLO (fewer = better) and the 633 PCV z. Null: CatBoost trained on permuted train labels x 20 (IC distribution).
Metrics on TEST: Spearman IC of score vs y; mean bp of top third minus bottom third (month-clustered t) overall and by era 2018 | 22-23 | 24-26; also walk-forward (expanding, refit each year on all prior years from 2019, predict year Y for 2020-2026) top-minus-bottom. PASS = boosted top-bottom beats the simple grade AND the null 95th percentile IC, same sign in all test eras. In-sample caveats as before."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_629_all_leads_all_books.py').read().split('ALL = {}')[0])
from scipy.stats import spearmanr
import lightgbm as lgb; from catboost import CatBoostRegressor; from sklearn.linear_model import Ridge
Wd = pd.read_pickle(SC + 'ext/wide_daily_ohlcv.pkl')
def cl(tk):
    c = R.daily_large(tk); return c
ex = []
for tk in THETA:
    X = pd.read_csv(UP + f'data/theta_feat2/{tk}.csv', parse_dates=['date']).set_index('date').sort_index(); z = lambda s: ((s - s.rolling(252, min_periods=60).mean()) / s.rolling(252, min_periods=60).std())
    f = pd.DataFrame({'tk': tk, 'day': X.index, 'zpcv': z(X['pc_vol']).clip(-3, 3).values, 'zsk': z(X['skew']).clip(-3, 3).values})
    for c in ('vanna', 'vega', 'dex', 'short_share', 'pc_oi', 'iv30'): f['r_' + c] = rk(X[c]).values
    for c in [c for c in f.columns if c not in ('tk', 'day')]: f[c] = f[c].shift(1)
    ex.append(f)
EX = pd.concat(ex)
spy = Wd['SPY']['close'].dropna(); spy.index = pd.to_datetime(spy.index).normalize(); spy_r5 = spy.pct_change(5).shift(1); spy_dd = (spy / spy.rolling(20).max() - 1).shift(1)
def price_feats(D):
    out = []
    for tk, g in D.groupby('tk'):
        d = R.daily_large(tk); c = d['close'].dropna(); h, l = d['high'], d['low']; atr = ((h - l) / c).rolling(20).mean().shift(1); g = g.copy()
        ix = lambda s: s.reindex(g.day, method='ffill').values
        g['dd20'] = ix((c / c.rolling(20).max() - 1).shift(1)); g['r5'] = ix(c.pct_change(5).shift(1)); g['atrp'] = ix(atr); g['r1'] = ix(c.pct_change().shift(1)); out.append(g)
    D = pd.concat(out); D['spy_r5'] = spy_r5.reindex(D.day, method='ffill').values; D['spy_dd'] = spy_dd.reindex(D.day, method='ffill').values; return D
Wt = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); Wt = Wt[Wt.sp & (Wt.ratio >= 1.5) & Wt.tk.isin(THETA)].copy(); Wt['t'] = pd.to_datetime(Wt.entry); Wt['y'] = Wt.ret
RXL = {tk: rxtab(R.daily_large(tk)['close'].dropna(), lload(tk)) for tk in Wt.tk.unique()}
FEATS = ['gex_r', 'charm_r', 'pcv_r', 'totv_r', 'term', 'skew_xs', 'skew_own', 'zpcv', 'zsk', 'r_vanna', 'r_vega', 'r_dex', 'r_short_share', 'r_pc_oi', 'r_iv30', 'dd20', 'r5', 'atrp', 'r1', 'spy_r5', 'spy_dd', 'ratio', 'liq', 'tod', 'dow', 'SELLCLUS', 'BUY', 'hx', 'EARNUP20']
def tcl(A, B, mon):
    dd = pd.concat([A.assign(s=1), B.assign(s=-1)]); g = dd.groupby(dd.mon).apply(lambda x: pd.Series(dict(n1=(x.s == 1).sum(), n0=(x.s == -1).sum(), s1=x.y[x.s == 1].sum(), s0=x.y[x.s == -1].sum()))); m1, m0 = A.y.mean(), B.y.mean()
    se = np.sqrt((((g.s1 - g.n1 * m1) / len(A) - (g.s0 - g.n0 * m0) / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
def models(Xtr, ytr, Xte, seed=0):
    yw = np.clip(ytr, np.quantile(ytr, .01), np.quantile(ytr, .99)); mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-9; out = {}
    cb = CatBoostRegressor(depth=3, iterations=300, learning_rate=.03, l2_leaf_reg=10, verbose=0, random_seed=seed, thread_count=4); cb.fit(Xtr, yw); out['CatBoost'] = cb.predict(Xte)
    lg = lgb.LGBMRegressor(num_leaves=4, min_child_samples=100, n_estimators=300, learning_rate=.03, subsample=.7, subsample_freq=1, colsample_bytree=.7, verbose=-1, random_state=seed); lg.fit(Xtr, yw); out['LightGBM'] = lg.predict(Xte)
    A = np.nan_to_num((Xtr - mu) / sd); B = np.nan_to_num((Xte - mu) / sd); out['Ridge'] = Ridge(alpha=300).fit(A, yw).predict(B); return out
def tb(D, s, sc):  # top third minus bottom third by score
    q1, q2 = s.quantile([1 / 3, 2 / 3]); A = D[s >= q2]; B = D[s <= q1]; return (A.y.mean() - B.y.mean()) * sc, tcl(A, B, None)
for name, h in (('LARGE-15m', False), ('LARGE-1h', True)):
    D = Wt[Wt.h1 == h][['tk', 't', 'y', 'ratio', 'liq']].copy(); D = build(D, RXL); D = D.merge(EX, on=['tk', 'day'], how='left'); D = price_feats(D); D['tod'] = D.t.dt.hour * 60 + D.t.dt.minute; D['dow'] = D.t.dt.dayofweek; D['mon'] = D.t.dt.to_period('M')
    D['grade'] = -(D[['TINV', 'HOT', 'XSKEWHI', 'CHMLO']].fillna(0).sum(axis=1)); y = D.t.dt.year; D['era'] = np.select([y <= 2018, y <= 2021, y <= 2023], ['18', '19-21', '22-23'], '24-26'); tr = D.era == '19-21'; te = ~tr; sc = 1e4
    D = D.reset_index(drop=True); Xa = D[FEATS].astype(float).values; print(f'\n##### {name}: n {len(D)} train {int(tr.sum())} test {int(te.sum())}; base train {D[tr].y.mean()*sc:+.1f} test {D[te].y.mean()*sc:+.1f}bp')
    MS = models(Xa[tr], D.y[tr].values, Xa[te]); MS['grade (4 bad flags)'] = D.grade[te].values; MS['PCV z (633)'] = D.zpcv[te].fillna(0).values; T = D[te].reset_index(drop=True)
    print(f'{"model":22s} {"IC":>7s} {"top-bot bp":>10s} {"t":>5s} | by era top-bot bp (18 | 22-23 | 24-26)')
    for m, s in MS.items():
        s = pd.Series(s); ic = spearmanr(s, T.y)[0]; d, t = tb(T, s, sc); es = []
        for e in ('18', '22-23', '24-26'):
            k = T.era == e; es.append(f'{tb(T[k].reset_index(drop=True), s[k].reset_index(drop=True), sc)[0]:+7.0f}' if k.sum() > 90 else '    --')
        print(f'{m:22s} {ic:+7.3f} {d:+10.1f} {t:+5.1f} | ' + ' | '.join(es))
    nulls = []
    for i in range(20):
        yp = np.random.RandomState(i).permutation(D.y[tr].values); p = CatBoostRegressor(depth=3, iterations=300, learning_rate=.03, l2_leaf_reg=10, verbose=0, random_seed=i, thread_count=4).fit(Xa[tr], np.clip(yp, np.quantile(yp, .01), np.quantile(yp, .99))).predict(Xa[te]); nulls.append(spearmanr(p, T.y)[0])
    print(f'  null (permuted-label CatBoost) IC: mean {np.mean(nulls):+.3f} 95th pct {np.percentile(nulls, 95):+.3f} max {np.max(nulls):+.3f}')
    cbm = CatBoostRegressor(depth=3, iterations=300, learning_rate=.03, l2_leaf_reg=10, verbose=0, random_seed=0, thread_count=4).fit(Xa[tr], np.clip(D.y[tr].values, np.quantile(D.y[tr], .01), np.quantile(D.y[tr], .99))); imp = pd.Series(cbm.get_feature_importance(), FEATS).sort_values(ascending=False); print('  top CatBoost importances: ' + ', '.join(f'{k} {v:.0f}' for k, v in imp.head(8).items()))
    print('  walk-forward (expanding from 2019, predict next year; CatBoost top-bottom bp, IC):')
    wf = []
    for Y in range(2020, 2027):
        a = D.t.dt.year < Y; b = D.t.dt.year == Y
        if a.sum() < 600 or b.sum() < 150: continue
        s = pd.Series(models(Xa[a], D.y[a].values, Xa[b])['CatBoost']); T2 = D[b].reset_index(drop=True); d, t = tb(T2, s, sc); g = D.grade[b].reset_index(drop=True); dg, _ = tb(T2, g + np.random.RandomState(0).rand(len(g)) * 1e-6, sc); wf.append((Y, d, dg, spearmanr(s, T2.y)[0]))
    print('   ' + ' | '.join(f'{Y}: {d:+.0f} (grade {dg:+.0f}, IC {ic:+.2f})' for Y, d, dg, ic in wf))
