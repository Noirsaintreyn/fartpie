"""Nov 30 2026 (Rey: a fall with no explanation is technical and should revert to fair value; a fall with news/financial cause is probably real). Hypothesis (declared, mechanism: an unexplained decline is liquidity/positioning and mean-reverts; an information decline reprices value permanently): among flips that follow a real fall, flips whose fall was NOT news-driven return MORE than flips whose fall had a filing. Fall = flip-day close vs the high of the prior 60 sessions, dd60 <= -10% (large) / <= -20% (small). NEWS_ANY = any substantive 8-K (not only 9.01/5.07) filed from the high date through the flip day; NEWS_WORST = the single worst day in the fall has an 8-K filed that day or the prior day (the cause of the biggest drop). 8-K from SEC submissions (cache from 578). Direction declared: NEWS coefficient NEGATIVE. 4 tests; admit |t|>=2.5 test, same negative sign in train/22-23/24-26."""
import sys, os, glob, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); sys.path.insert(0, '.'); import report_561_anchored_vwap_flips as R
K = pickle.load(open(R.S + 'k8_cache.pkl', 'rb')); W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb'))
for k in K:
    if K[k] is not None and len(K[k]): K[k] = K[k][K[k]['items'].astype(str).map(lambda s: bool(set(s.split(',')) - {'9.01', '5.07', ''}))]
def fall(c, d):
    s = c[:d]
    if len(s) < 61: return None
    w = s.iloc[-61:]; hd = w.iloc[:-1].idxmax(); dd = w.iloc[-1] / w.iloc[:-1].max() - 1; seg = s[hd:]; r = seg.pct_change().dropna()
    return dd, hd, (r.idxmin() if len(r) else None)
def enrich(D, getc, thr):
    nd, na, nw = [], [], []
    for t, d in zip(D.tk, D.day):
        c = getc(t); k = K.get(t); f = fall(c, d) if c is not None else None
        if f is None or k is None: nd.append(np.nan); na.append(np.nan); nw.append(np.nan); continue
        dd, hd, wd = f; nd.append(dd); fd = k.filingDate
        na.append(float(((fd >= hd) & (fd <= d)).any())); nw.append(float(((fd >= wd - pd.Timedelta(days=1)) & (fd <= wd)).any()) if wd is not None else np.nan)
    D['dd'] = nd; D['NEWS_ANY'] = na; D['NEWS_WORST'] = nw; return D[D.dd <= thr].copy()
def test(D, c, y):
    out = f'   {c:<10}'; rr = {}
    for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel & D[c].notna()]; on = g[c] > 0
        if on.sum() < 15 or (~on).sum() < 15: out += f'| {per}: n={len(g)}(on {int(on.sum())}) '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: news{int(on.sum()):4d} vs none{int((~on).sum()):4d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f} med {g[y][on].median()*100:+5.1f}/{g[y][~on].median()*100:+5.1f} '
    print(out); te = rr.get('test')
    if te and abs(te[1]) >= 2.5 and te[0] < 0 and all(p in rr and rr[p][0] < 0 for p in ('train', '2022-23', '2024-26')): print(f'   >> ADMIT {c} t {te[1]:+.1f}')
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B['era'] = R.eraof(B.day)
px = {os.path.basename(p)[:-8]: R.daily_large(os.path.basename(p)[:-8]) for p in glob.glob('data/yahoo/daily_v/*.parquet')}
F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['raw'] = F.r; F['day'] = F.d.dt.normalize(); F['era'] = R.eraof(F.day)
for nm, D, g, thr in (('LARGE 54', B, lambda t: px[t].close if px.get(t) is not None else None, -.10), ('SMALL sub-$5', F, lambda t: W[t].close if t in W else None, -.20)):
    n0 = len(D); E = enrich(D.reset_index(drop=True), g, thr); print(f'\n===== {nm}: {n0} flips, {len(E)} after a fall (dd60 <= {thr:.0%}); news-any {E.NEWS_ANY.mean():.0%}, news-worst-day {E.NEWS_WORST.mean():.0%}')
    base = E.groupby('era').y.agg(['count', 'mean', 'median']); print('   fall-flip mean/median by era:', {k: (int(v['count']), round(v['mean'] * 100, 2), round(v['median'] * 100, 1)) for k, v in base.iterrows()})
    for c in ('NEWS_ANY', 'NEWS_WORST'): test(E, c, 'y')
    if nm != 'LARGE 54': print('   (raw)'); [test(E, c, 'raw') for c in ('NEWS_ANY', 'NEWS_WORST')]
