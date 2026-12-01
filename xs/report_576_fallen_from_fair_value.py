"""Nov 30 2026 (Rey: find stocks that fell too far from fair value and look for flips there; does not like flips at the highs): flips by (1) drawdown from the trailing 252-session high at the flip day (price only) on both books, (2) valuation vs own history (large caps only: price / latest filed annual diluted EPS, log-PE z-score vs own prior 5y; low z = cheap vs its own norm) and (3) 'at the highs' flag = within 5% of the 252d high. Same flips/returns as 573 (vector exit; b302 15m large, flip_history small winsorized). Declared direction: deeper drawdown / lower PE z BETTER. 5 tests, admit |t|>=2.6 in test, same sign train/22-23/24-26, top vs bottom tercile (train-frozen cuts), date-clustered; small also median and share <=-20%."""
import sys, os, json, pickle, glob, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
def tert(D, c, y, tag, hi_is_on=True, med=False):
    tr = D.era == '2019-21'; v = D[c]; lo, hi = v[tr].quantile([1 / 3, 2 / 3]); out = f'   {tag:<26}'; rr = {}
    for per, sel in (('train', tr), ('test', ~tr), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel & ((v <= lo) | (v >= hi)) & v.notna()]; on = (g[c] <= lo) if not hi_is_on else (g[c] >= hi)
        if len(g) < 60 or on.sum() < 20 or (~on).sum() < 20: out += f'| {per}: n/a '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: n{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f}' + (f' med {g[y][on].median()*100:+5.1f}/{g[y][~on].median()*100:+5.1f} <=-20% {(g[y][on] <= -.2).mean():.0%}/{(g[y][~on] <= -.2).mean():.0%} ' if med else ' ')
    print(out); te = rr.get('test')
    if te and abs(te[1]) >= 2.6 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '2022-23', '2024-26')): print(f'   >> ADMIT {tag} test t {te[1]:+.1f}')
def dd252(q, d):
    s = q.close[:d]; return s.iloc[-1] / s.iloc[-252:].max() - 1 if len(s) >= 120 else np.nan
# ---- small
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['raw'] = F.r; F['day'] = F.d.dt.normalize(); F['era'] = R.eraof(F.day)
F['dd'] = [dd252(W[t], d) if t in W else np.nan for t, d in zip(F.tk, F.d)]; F['hi5'] = (F.dd >= -.05).astype(float)
print(f'===== SMALL: flips {len(F)}, dd252 coverage {F.dd.notna().mean():.0%}, share within 5% of 252d high {F.hi5.mean():.0%}')
tert(F, 'dd', 'y', 'deeper drawdown (winsor)', hi_is_on=False); tert(F, 'dd', 'raw', 'deeper drawdown (raw)', hi_is_on=False, med=True)
# ---- large
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B['era'] = R.eraof(B.day)
px = {}
for p in glob.glob('data/yahoo/daily_v/*.parquet'):
    tk = os.path.basename(p)[:-8]; px[tk] = R.daily_large(tk)
B['dd'] = [dd252(px[t], d) if px.get(t) is not None else np.nan for t, d in zip(B.tk, B.day)]; B['hi5'] = (B.dd >= -.05).astype(float)
def eps_series(tk):
    f = f'data/fund/sec/{tk}.json'
    if not os.path.exists(f): return None
    g = json.load(open(f))['facts']['us-gaap']; rows = []
    for u in g.get('EarningsPerShareDiluted', {}).get('units', {}).values():
        for r in u:
            if 'start' in r and 350 <= (pd.Timestamp(r['end']) - pd.Timestamp(r['start'])).days <= 380: rows.append((pd.Timestamp(r['filed']), r['val']))
    if not rows: return None
    s = pd.DataFrame(rows, columns=['f', 'v']).sort_values('f').drop_duplicates('f', keep='last').set_index('f').v; return s
Z = {}
for tk, q in px.items():
    if q is None: continue
    e = eps_series(tk)
    if e is None: continue
    ee = e.reindex(q.index.union(e.index)).ffill().reindex(q.index); pe = (q.close / ee.where(ee > 0)).where(lambda s: s > 0); lp = np.log(pe); z = (lp - lp.rolling(1260, min_periods=500).mean().shift(1)) / lp.rolling(1260, min_periods=500).std().shift(1); Z[tk] = z
B['pez'] = [Z[t].get(d, np.nan) if t in Z and d in Z[t].index else np.nan for t, d in zip(B.tk, B.day)]
print(f'\n===== LARGE 54: flips {len(B)}, dd252 coverage {B.dd.notna().mean():.0%}, PE-z coverage {B.pez.notna().mean():.0%}, share within 5% of 252d high {B.hi5.mean():.0%}')
tert(B, 'dd', 'y', 'deeper drawdown', hi_is_on=False); tert(B, 'pez', 'y', 'cheaper vs own PE history', hi_is_on=False)
print('   at-the-highs flag (within 5% of 252d high) vs not:')
for nm, D, y in (('SMALL', F, 'y'), ('LARGE', B, 'y')):
    D = D.dropna(subset=['dd']); out = f'   {nm:<6}'
    for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel]; on = g.hi5 > 0
        if on.sum() < 20: out += f'| {per}: n={on.sum()} '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); out += f'| {per}: n_hi{int(on.sum()):5d} at-high minus other {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f} '
    print(out)
