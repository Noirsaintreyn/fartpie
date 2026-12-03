"""Report 605 (Dec 2 2026): ANCHORED VWAP / EMA from swing highs and lows on the LARGE-cap (b302, 12,360 daily flips, 54 names, long only, ret) and SMALL-cap (sub-$5 flip_history, long only, winsorized r and share reaching +50%) books. DECLARED BEFORE RESULTS. (604 = NQ legs: only EMA-from-swing leaned.)
Features at the session BEFORE the flip day (point in time), daily bars, pivots = 5-day fractals (k=5 each side, usable only after k sessions close):
 LO_V = (close - AVWAP anchored at last confirmed swing LOW)/ATR14 ; LO_E = same with EMA20 seeded at that pivot  -> buyers' cost basis since the low. Declared direction: HIGHER = better (buyers in profit, support; 604 mechanism).
 HI_V = (close - AVWAP anchored at last confirmed swing HIGH)/ATR14 ; HI_E = EMA20 from that pivot -> overhead supply cost basis. Declared direction: HIGHER (price has reclaimed the supply cost) = better; deeply negative = trapped holders overhead.
Reading: top vs bottom tercile (train 2019-21 cuts frozen), date-clustered OLS, by era train | test | 2022-23 | 2024-26. 4 features x 3 targets/books = 12 tests, so only the repo's bar counts: test |t|>=2.8 and same sign in train, 2022-23 and 2024-26 (ADMIT). Sign check on 604: for NQ EMA lean was positive (higher better).
"""
import sys, os, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R
K = 5
def feats(q):
    q = q[['high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]; n = len(q); H, L, C = q.high.values, q.low.values, q.close.values; V = q.volume.values.astype(float); TP = (H + L + C) / 3
    pc = np.r_[np.nan, C[:-1]]; tr = np.nanmax(np.c_[H - L, np.abs(H - pc), np.abs(L - pc)], axis=1); atr = pd.Series(tr).rolling(14).mean().values
    cp = np.cumsum(TP * V); cv = np.cumsum(V); out = np.full((n, 4), np.nan); a = 2 / 21; st = {}
    for kind, arr, cmp in (('lo', L, np.less_equal), ('hi', H, np.greater_equal)):
        p = None; e = np.nan
        for j in range(2 * K, n):
            c = j - K; w = arr[c - K:c + K + 1]
            if (arr[c] == w.min() if kind == 'lo' else arr[c] == w.max()):
                p = c; e = C[p]
                for i in range(p + 1, j + 1): e = a * C[i] + (1 - a) * e
            elif p is not None: e = a * C[j] + (1 - a) * e
            if p is None or np.isnan(atr[j]) or atr[j] <= 0: continue
            vw = (cp[j] - (cp[p - 1] if p > 0 else 0)) / max(cv[j] - (cv[p - 1] if p > 0 else 0), 1)
            o = 0 if kind == 'lo' else 2; out[j, o] = (C[j] - vw) / atr[j]; out[j, o + 1] = (C[j] - e) / atr[j]
    return pd.DataFrame(out, index=q.index, columns=['LO_V', 'LO_E', 'HI_V', 'HI_E'])
def attach(D, bars):
    cache = {}; res = []
    for t, d in zip(D.tk, D.day):
        if t not in cache:
            q = bars(t); cache[t] = feats(q) if q is not None and len(q) > 300 else None
        f = cache[t]
        if f is None: res.append([np.nan] * 4); continue
        j = f.index.searchsorted(pd.Timestamp(d)) - 1; res.append(list(f.iloc[j]) if j >= 0 else [np.nan] * 4)
    return pd.concat([D.reset_index(drop=True), pd.DataFrame(res, columns=['LO_V', 'LO_E', 'HI_V', 'HI_E'])], axis=1)
def tert(D, c, y, tag):
    tr = D.era == '2019-21'; v = D[c]; lo, hi = v[tr].quantile([1 / 3, 2 / 3]); out = f'   {tag:<7}'; rr = {}
    for per, sel in (('train', tr), ('test', ~tr), ('22-23', D.era == '2022-23'), ('24-26', D.era == '2024-26')):
        g = D[sel & ((v <= lo) | (v >= hi)) & v.notna()]; on = g[c] >= hi
        if len(g) < 60 or on.sum() < 20 or (~on).sum() < 20: out += f'| {per}: n/a '; continue
        f = sm.OLS(g[y], sm.add_constant(on.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); rr[per] = (f.params.iloc[1], f.tvalues.iloc[1])
        out += f'| {per}: n{len(g):5d} {f.params.iloc[1]*100:+6.2f}pp t{f.tvalues.iloc[1]:+5.1f} '
    print(out + f' [cuts {lo:+.2f},{hi:+.2f}]'); te = rr.get('test')
    if te and abs(te[1]) >= 2.8 and all(p in rr and np.sign(rr[p][0]) == np.sign(te[0]) for p in ('train', '22-23', '24-26')): print(f'   >> ADMIT {tag} test t {te[1]:+.1f}')
def run(name, D, ys, bars):
    D = attach(D, bars); D['era'] = R.eraof(D.day); print(f'\n===== {name}: flips {len(D)}; coverage ' + ' '.join(f'{c} {D[c].notna().mean():.0%}' for c in ['LO_V', 'LO_E', 'HI_V', 'HI_E']))
    for y in ys:
        print(f'  -- target {y} (top third minus bottom third, pp)')
        for c in ['LO_V', 'LO_E', 'HI_V', 'HI_E']: tert(D, c, y, c)
B = pd.read_parquet(R.S + 'b302.parquet'); B['day'] = pd.to_datetime(B.entry).dt.normalize(); B['y'] = B.ret; B = B[['tk', 'day', 'y']]
run('LARGE 54 (b302)', B, ['y'], R.daily_large)
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['y'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['r50'] = (F.PEAK >= .5).astype(float); F['day'] = F.d.dt.normalize(); F = F[['tk', 'day', 'y', 'r50']]
run('SMALL sub-$5', F, ['y', 'r50'], lambda t: W.get(t))
