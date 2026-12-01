"""Nov 30 2026 (Rey: 'find cheap RELATIVELY - valued 65-80 and falls to 50 is a better flip; overhead volume, VWAP z-score weekly/monthly/quarterly/annual, or overhead POC z'): price-only proxy for 'cheap vs where the stock normally trades/where volume was done'.
Features at the session BEFORE the flip day (point in time), daily bars: z_W/z_M/z_Q/z_Y = (close - anchored VWAP)/volume-weighted sd for the current calendar week/month/quarter/year (min 3/5/10/20 sessions into the anchor), z_252 = same with a trailing 252-session VWAP (no resets), z_poc = (close - POC)/ATR14 with POC = highest-volume price bin (60 bins of typical price) of the trailing 252 sessions, over = share of that 252-session volume traded ABOVE the close (overhead supply, descriptive, two-sided).
Declared direction: LOWER z (cheaper vs its own norm) = BETTER, bottom vs top tercile (train 2019-21 cuts frozen), date-clustered; COMP = mean train-percentile rank of the 6 z's (low = cheaper). 6 z + COMP = 7 tests x 2 books (large daily b302 flips, small flip_history winsorized) = 14, Bonferroni |t|>=2.8 in test, same sign train/2022-23/2024-26. Small also median and share <=-20%."""
import sys, os, glob, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
def tert(D, c, y, tag, med=False, hi_is_on=False):
    tr = D.era == '2019-21'; v = D[c]; lo, hi = v[tr].quantile([1 / 3, 2 / 3]); out = f'   {tag:<8}'; rr = {}
    for per, sel in (('train', tr), ('test', ~tr), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        g = D[sel & ((v <= lo) | (v >= hi)) & v.notna()]; on = (g[c] >= hi) if hi_is_on else (g[c] <= lo)
        if len(g) < 60 or on.sum() < 20 or (~on).sum() < 20: out += f'| {per}: n/a '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: n{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f}' + (f' med {g[y][on].median()*100:+5.1f}/{g[y][~on].median()*100:+5.1f} <=-20% {(g[y][on] <= -.2).mean():.0%}/{(g[y][~on] <= -.2).mean():.0%} ' if med else ' ')
    print(out); te = rr.get('test')
    if te and abs(te[1]) >= 2.8 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '2022-23', '2024-26')): print(f'   >> ADMIT {tag} test t {te[1]:+.1f}')
def feats(q):
    q = q[['high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]; tp = ((q.high + q.low + q.close) / 3); v = q.volume.astype(float); idx = q.index; out = pd.DataFrame(index=idx)
    for nm, key, mb in (('z_W', idx.to_period('W').astype(str), 3), ('z_M', idx.to_period('M').astype(str), 5), ('z_Q', idx.to_period('Q').astype(str), 10), ('z_Y', idx.year.astype(str), 20)):
        k = pd.Series(key, index=idx); cv = v.groupby(k).cumsum(); m = (tp * v).groupby(k).cumsum() / cv; var = (tp ** 2 * v).groupby(k).cumsum() / cv - m ** 2; sd = np.sqrt(var.clip(lower=0)); n = k.groupby(k).cumcount() + 1
        out[nm] = ((q.close - m) / sd.replace(0, np.nan)).where(n >= mb)
    cv = v.rolling(252, min_periods=120).sum(); m = (tp * v).rolling(252, min_periods=120).sum() / cv; var = (tp ** 2 * v).rolling(252, min_periods=120).sum() / cv - m ** 2; out['z_252'] = (q.close - m) / np.sqrt(var.clip(lower=0)).replace(0, np.nan)
    pc = q.close.shift(1); atr = pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    tpv, vv, cc = tp.values, v.values, q.close.values; poc = np.full(len(q), np.nan); over = np.full(len(q), np.nan)
    for i in range(120, len(q)):
        s = max(0, i - 251); p = tpv[s:i + 1]; w = vv[s:i + 1]; lo_, hi_ = p.min(), p.max()
        if hi_ <= lo_: continue
        b = np.minimum(((p - lo_) / (hi_ - lo_) * 60).astype(int), 59); h = np.bincount(b, weights=w, minlength=60); poc[i] = lo_ + (h.argmax() + .5) * (hi_ - lo_) / 60; over[i] = w[p > cc[i]].sum() / w.sum()
    out['z_poc'] = (q.close.values - poc) / atr.values; out['over'] = over; return out
def attach(D, tkc, dcol, bars):
    cache = {}; res = []
    for t, d in zip(D[tkc], D[dcol]):
        if t not in cache:
            q = bars(t); cache[t] = feats(q) if q is not None and len(q) > 300 else None
        f = cache[t]
        if f is None: res.append([np.nan] * 8); continue
        j = f.index.searchsorted(pd.Timestamp(d)) - 1; res.append(list(f.iloc[j]) if j >= 0 else [np.nan] * 8)
    return pd.concat([D.reset_index(drop=True), pd.DataFrame(res, columns=['z_W', 'z_M', 'z_Q', 'z_Y', 'z_252', 'z_poc', 'over'][:len(res[0])] if len(res[0]) == 7 else None)], axis=1)
def run(name, D, y, bars, raw=None):
    D = attach(D, 'tk', 'day', bars); D['era'] = R.eraof(D.day); Z = ['z_W', 'z_M', 'z_Q', 'z_Y', 'z_252', 'z_poc']; tr = D.era == '2019-21'
    for c in Z: lo = D.loc[tr, c].dropna(); D[c + '_r'] = D[c].apply(lambda x: np.nan if x != x else (lo < x).mean())
    D['comp'] = D[[c + '_r' for c in Z]].mean(axis=1, skipna=False)
    print(f'\n===== {name}: flips {len(D)}; coverage ' + ' '.join(f'{c} {D[c].notna().mean():.0%}' for c in Z + ['over']))
    for c in Z + ['comp']: tert(D, c, y, c, med=raw is not None)
    tert(D, 'over', y, 'over(hi)', hi_is_on=True)
    if raw: print('   (raw mean, same tests)'); [tert(D.assign(y2=D[raw]), c, 'y2', c + '_raw', med=True) for c in ('z_Q', 'z_Y', 'z_poc', 'comp')]
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B = B[['tk', 'day', 'y']]
run('LARGE 54 (b302)', B, 'y', R.daily_large)
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['raw'] = F.r; F['day'] = F.d.dt.normalize(); F = F[['tk', 'day', 'y', 'raw']]
run('SMALL sub-$5', F, 'y', lambda t: W.get(t), raw='raw')
