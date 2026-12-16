"""Report 746 (IDEOLOGY 746): strong-but-not-extended - higher-timeframe vector distance, run-up, own extension; descriptive, rules, small pooled learner."""
import os, sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingClassifier
from report_689_reversal_regime import SP
from report_707_learner_largecap import UP, clean
from report_713_dealer_learner import online
from report_718_intraday_learner import day_cut, mstats
from report_736_vector_stories import load15
from report_740_afml_lc import wbook, verdict, ec, E3

TFS = ('15m', '1h', '4h'); HT = {'15m': ('RTH1H', 'RTH4H'), '1h': ('RTH4H', 'D'), '4h': ('D', None)}
M = ['EXT_OWN', 'PUSH8', 'RUN1D', 'RUN5D', 'HTF1', 'HTF2', 'STR', 'RVOL', 'HTFS', 'ATRP']

def runups(A, RAW):
    files = {os.path.basename(f).split('_15m_')[0]: f for f in sorted(glob.glob(UP + 'lse_ohlcv_cache/*_15m_*.parquet'))}; out = []
    for tk, g in A.groupby('tk'):
        H = load15(files[tk]); m = H.index.hour * 60 + H.index.minute; H = H[(m >= 570) & (m < 960)]; end = (H.index + pd.Timedelta('15min')).values; lo = H.low.values; c = H.close.values
        q = clean(RAW[tk]); ix = pd.DatetimeIndex(pd.to_datetime(q.index)); q.index = ix.tz_localize(None) if ix.tz is not None else ix
        tr = pd.concat([q.high - q.low, (q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs()], axis=1).max(axis=1); atr = tr.rolling(14).mean()
        r1, r5 = np.full(len(g), np.nan), np.full(len(g), np.nan)
        for j, e in enumerate(g.t.values):
            k = np.searchsorted(end, e, side='right') - 1; d = np.searchsorted(atr.index.values, np.datetime64(pd.Timestamp(e).normalize()), side='left') - 1
            if k < 130 or d < 0 or not atr.iloc[d] > 0: continue
            a = atr.iloc[d]; r1[j] = (c[k] - lo[k - 25:k + 1].min()) / a; r5[j] = (c[k] - lo[k - 129:k + 1].min()) / a
        out.append(pd.DataFrame({'RUN1D': r1, 'RUN5D': r5}, index=g.index))
    return pd.concat(out)

def ogbm(T, feats, window=300):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < window or Wn.y.nunique() < 2: continue
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=.05, subsample=.8, random_state=0).fit(Wn[feats].values, Wn.y.values)
        sc[today] = m.predict_proba(T.loc[today, feats].values)[:, 1]
    return sc

if __name__ == '__main__':
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A['y'] = (A.net > 0).astype(int)
    ST = pd.read_pickle(SP + 's736.pkl'); A = A.merge(ST.drop_duplicates(['tk', 't']), on=['tk', 't'], how='inner').sort_values('t').reset_index(drop=True)
    f = SP + 's746_run.pkl'
    if os.path.exists(f): RU = pd.read_pickle(f)
    else: RU = runups(A, pd.read_pickle(SP + 'daily660.pkl')); RU.to_pickle(f)
    A = A.join(RU); A['EXT_OWN'] = A.RISK; A['PUSH8'] = A.PUSH
    A['HTF1'] = [r[HT[tf][0] + '_DIST'] for tf, (_, r) in zip(A.tf, A.iterrows())]
    A['HTF2'] = [r[HT[tf][1] + '_DIST'] if HT[tf][1] else np.nan for tf, (_, r) in zip(A.tf, A.iterrows())]
    A['run'] = A.groupby('tf').net.transform(lambda x: (x >= x.quantile(.9)).astype(float)); A['m'] = A.t.dt.to_period('M').astype(str)
    print(f"746: {len(A)} long flips | medians by timeframe:\n" + A.groupby('tf')[['EXT_OWN', 'PUSH8', 'RUN1D', 'RUN5D', 'HTF1', 'HTF2', 'STR']].median().round(2).to_string())
    print('\nA descriptive: top-minus-bottom tercile (top = most extended / strongest), mean net pp (t) and runner share pp (t); train 19-21 | test 2018+22+')
    tr = A.t.dt.year.between(2019, 2021); solid = []
    for tf in TFS:
        Q = A[A.tf == tf]; print(f"  {tf}:")
        for x in M:
            q = Q[Q[x].notna()]
            if q[x].nunique() < 5: continue
            cut = q[x].quantile([1 / 3, 2 / 3]).values; hi, lo = q[x] >= cut[1], q[x] <= cut[0]; res = []
            for nm, mm in (('train', tr.loc[q.index]), ('test', ~tr.loc[q.index])):
                z = q[mm & (hi | lo)]; X = sm.add_constant(hi.loc[z.index].astype(float)); g = z.m.values
                f1 = sm.OLS(z.net.values, X).fit(cov_type='cluster', cov_kwds={'groups': g}); f2 = sm.OLS(z.run.values, X).fit(cov_type='cluster', cov_kwds={'groups': g})
                res.append((f1.params.iloc[1], f1.tvalues.iloc[1], f2.params.iloc[1], f2.tvalues.iloc[1]))
            s = 'SOLID' if all(abs(r[1]) >= 2 for r in res) and np.sign(res[0][1]) == np.sign(res[1][1]) else ''
            if s: solid.append(f'{tf} {x}')
            print(f"    {x:8s} net {res[0][0]:+.2%} (t {res[0][1]:+.1f}) | {res[1][0]:+.2%} (t {res[1][1]:+.1f})   runners {res[0][2]:+.1%} (t {res[0][3]:+.1f}) | {res[1][2]:+.1%} (t {res[1][3]:+.1f}) {s}")
    print('  SOLID: ' + (', '.join(solid) if solid else 'none'))
    # C learners (pooled)
    for tf in TFS: A['TF_' + tf] = (A.tf == tf).astype(float)
    F = M + ['TF_' + tf for tf in TFS]; X = A[F].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); A[F] = X.fillna(X.median()).fillna(0)
    A['SX_LR'] = online(A, 't', F, window=300); A['SX_GBM'] = ogbm(A, F); print('\n  learners scored', flush=True)
    for tf in TFS:
        Q = A[A.tf == tf].copy(); cd = 365 if tf == '4h' else 90
        Q['RUN_c'] = day_cut(Q, 'RUN1D', days=cd, q=2 / 3); Q['HTF_c'] = day_cut(Q, 'HTF1', days=cd, q=2 / 3)
        for v in ('SX_LR', 'SX_GBM'): Q[v + '_c'] = day_cut(Q, v, days=cd)
        S = Q[Q[['RUN_c', 'HTF_c', 'SX_LR_c', 'SX_GBM_c']].notna().all(axis=1)].copy(); bd = pd.bdate_range(S.t.min().normalize(), S.exit.max().normalize())
        ra, na = wbook(S, 'net', bd, rng=np.random.default_rng(1)); ca = mstats(ra)
        rnd = np.quantile([mstats(wbook(S[np.random.default_rng(200 + i).random(len(S)) < .2], 'net', bd, rng=np.random.default_rng(300 + i))[0])[0] for i in range(50)], .9)
        print(f"\n746 {tf} books from {S.t.min():%Y-%m-%d} ({len(S)} flips): ALL trades {na} CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%} | " + ' '.join(f"{e} {ec(ra, a, b):+.1%}" for e, (a, b) in E3) + f" | rand-20% 90th {rnd:.2f}")
        V = {'NX_RUN': (S[S.RUN1D < S.RUN_c], dict(rng=np.random.default_rng(1)), False), 'NX_HTF': (S[S.HTF1 < S.HTF_c], dict(rng=np.random.default_rng(1)), False),
             'SX_LR': (S[S.SX_LR >= S.SX_LR_c], {}, True), 'SX_GBM': (S[S.SX_GBM >= S.SX_GBM_c], {}, True)}
        for nm, (Dd, kw, learner) in V.items():
            r, n = wbook(Dd, nm if learner else 'net', bd, **kw); c = mstats(r); ok, ne, p = verdict(r, ra, bd); ok = ok and (c[0] > rnd if learner else True)
            print(f"  {nm:7s} trades {n:5d} mean net {Dd.net.mean():+.2%} vs {S.net.mean():+.2%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
                  + f" | eras >= {ne}/3, P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)
        if tf == '15m':
            sel = S[S.SX_GBM >= S.SX_GBM_c]; print('  SX_GBM 15m picks vs all, medians: ' + ', '.join(f"{x} {sel[x].median():.2f}/{S[x].median():.2f}" for x in ('EXT_OWN', 'RUN1D', 'HTF1', 'STR', 'RVOL')))
