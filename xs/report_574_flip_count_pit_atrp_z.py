"""Nov 30 2026: (1) 573 admitted 'flips that day' on large caps (+0.56pp, t+4.0) but that count includes flips AFTER this flip's entry (look-ahead). Re-test with point-in-time counts: flips entered earlier the same day (excluding self), flips on the previous trading day, flips in the prior 5 sessions (per-day average). Large (b302 15m, entry timestamp) and small (flip_history, day only: prior-day count and prior-5-session count).
(2) Rey: ATRP z-score on small caps: ATRP14/close at the flip-day close vs the name's OWN trailing 252-session mean/std (min 120), and vs the same-date cross-section (median/MAD of the 1,656 names). Top vs bottom tercile (cuts frozen on 2019-21), date-clustered OLS on winsorized net r, plus median and share of flips <= -20% (tail picker check). Declared: 3 PIT counts x 2 books + 2 z-scores = 8 tests, |t|>=2.7 in test, same sign train/2022-23/2024-26."""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
def tert(D, c, y, tag, med=False):
    tr = D.era == '2019-21'; v = D[c]; lo, hi = v[tr].quantile([1 / 3, 2 / 3]); out = f'   {tag:<18}'; rr = {}
    for per, sel in (('train', tr), ('test', ~tr), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel & ((v <= lo) | (v >= hi)) & v.notna()]; on = g[c] >= hi
        if len(g) < 60 or on.sum() < 20 or (~on).sum() < 20: out += f'| {per}: n/a '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: n{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f}' + (f' med {g[y][on].median()*100:+5.1f}/{g[y][~on].median()*100:+5.1f} <=-20%: {(g[y][on] <= -.2).mean():.0%}/{(g[y][~on] <= -.2).mean():.0%} ' if med else ' ')
    print(out); return rr
def verdict(tag, rr, th):
    te = rr.get('test')
    if te and abs(te[1]) >= th and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '2022-23', '2024-26')): print(f'   >> ADMIT {tag} test t {te[1]:+.1f}')
# ---- large
B = pd.read_parquet(R.S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['day'] = B.entry.dt.normalize(); B = B.sort_values('entry').reset_index(drop=True); B['y'] = B.ret; B['era'] = R.eraof(B.day)
B['n_before'] = B.groupby('day').cumcount()
cnt = B.groupby('day').size(); days = pd.DatetimeIndex(sorted(cnt.index)); cs = cnt.reindex(days)
B['prev1'] = B.day.map(dict(zip(days[1:], cs.values[:-1]))); B['prev5'] = B.day.map(dict(zip(days, cs.shift(1).rolling(5, min_periods=3).mean().values)))
print('===== LARGE 54: point-in-time flip counts (top minus bottom tercile; train-frozen cuts)')
for c, tag in (('n_before', 'flips earlier today'), ('prev1', 'flips prev day'), ('prev5', 'avg flips prev 5d')): verdict(tag, tert(B, c, 'y', tag), 2.7)
# ---- small
F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['raw'] = F.r; F['day'] = F.d.dt.normalize(); F['era'] = R.eraof(F.day)
cnt = F.groupby('day').size(); days = pd.DatetimeIndex(sorted(cnt.index)); cs = cnt.reindex(days)
F['prev1'] = F.day.map(dict(zip(days[1:], cs.values[:-1]))); F['prev5'] = F.day.map(dict(zip(days, cs.shift(1).rolling(5, min_periods=3).mean().values)))
print('\n===== SMALL: point-in-time flip counts'); 
for c, tag in (('prev1', 'flips prev day'), ('prev5', 'avg flips prev 5d')): verdict(tag, tert(F, c, 'y', tag), 2.7)
# ---- ATRP z on small
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); A = {}
for tk, q in W.items():
    if tk not in set(F.tk): continue
    q = q[['high', 'low', 'close']].dropna(); pc = q.close.shift(1); tr = pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1); A[tk] = (tr.rolling(14).mean() / q.close)
Aall = pd.DataFrame({tk: (lambda q: (pd.concat([q.high - q.low, (q.high - q.close.shift(1)).abs(), (q.low - q.close.shift(1)).abs()], axis=1).max(axis=1).rolling(14).mean() / q.close))(q[['high', 'low', 'close']].dropna()) for tk, q in list(W.items())[:900]})
med = Aall.median(axis=1); mad = (Aall.sub(med, axis=0)).abs().median(axis=1) * 1.4826
zs, zx = [], []
for _, r in F.iterrows():
    a = A.get(r.tk)
    if a is None or r.d not in a.index: zs.append(np.nan); zx.append(np.nan); continue
    s = a[:r.d]; h = s.iloc[-253:-1]
    zs.append((s.iloc[-1] - h.mean()) / h.std() if len(h.dropna()) >= 120 else np.nan); zx.append((s.iloc[-1] - med.get(r.d, np.nan)) / mad.get(r.d, np.nan))
F['z_own'] = zs; F['z_xs'] = zx; print(f'\n===== SMALL: ATRP z-score (own 252d history / cross-section of 900 names); coverage own {F.z_own.notna().mean():.0%}, xs {F.z_xs.notna().mean():.0%}')
F['yy'] = F.y
for c, tag in (('ATRP', 'ATRP level'), ('z_own', 'ATRP z (own hist)'), ('z_xs', 'ATRP z (xs)')): verdict(tag, tert(F, c, 'raw', tag, med=True), 2.7)
print('   (same on winsorized mean for the two z-scores)'); [verdict(t, tert(F, c, 'y', t), 2.7) for c, t in (('z_own', 'ATRP z (own) wins'), ('z_xs', 'ATRP z (xs) wins'))]
