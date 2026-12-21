"""816: ADX(14) z-score as NQ intraday context (IDEOLOGY 816)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
b = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').drop_duplicates('dt').set_index('dt')
sc = (b.sym != b.sym.shift()).to_numpy(copy=True); sc[0] = False; gap = np.where(sc, b.open.values - b.close.shift().values, 0.0); adj = np.cumsum(gap[::-1])[::-1] - gap
for c in ('open', 'high', 'low', 'close'): b[c] = b[c] + adj
b['day'] = pd.to_datetime(b['day'])
def rma(x, n): return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().values
def dmi(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); tr[0] = h[0] - l[0]
    up = np.r_[0, np.diff(h)]; dn = np.r_[0, -np.diff(l)]; pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = rma(tr, n); pdi = 100 * rma(pdm, n) / atr; mdi = 100 * rma(mdm, n) / atr; dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan)
    return rma(np.nan_to_num(dx), n), pdi, mdi, atr
def build(bars, H):
    """bars: all-hours OHLC with day / rth; H = bars in the next hour"""
    h, l, c = bars.high.values, bars.low.values, bars.close.values; adx, pdi, mdi, atr = dmi(h, l, c)
    X = pd.DataFrame(dict(adx=adx, dir=np.sign(pdi - mdi), atr=atr, c=c, h=h, l=l, day=bars.day.values, rth=bars.rth.values), index=bars.index)
    X['slot'] = X.index.hour * 60 + X.index.minute
    for col, out in (('adx', 'ADXZ'), ('atr', 'ATRZ')):
        g = X.groupby('slot')[col]; mu = g.transform(lambda s: s.shift(1).rolling(20, min_periods=15).mean()); sd = g.transform(lambda s: s.shift(1).rolling(20, min_periods=15).std())
        X[out] = (X[col] - mu) / sd
    X['ADXZ1000'] = (X.adx - X.adx.rolling(1000).mean()) / X.adx.rolling(1000).std()
    n = len(X); idx = np.arange(n); same = np.zeros(n, bool); fH = np.full(n, np.nan); fL = np.full(n, np.nan); fC = np.full(n, np.nan); path = np.full(n, np.nan); pastE = np.full(n, np.nan)
    dayv = X.day.values; rthv = X.rth.values
    for k in range(1, H + 1):
        pass
    ok = np.r_[[(i + H < n) and dayv[i + H] == dayv[i] and rthv[i + H] for i in range(n)]] if False else None
    j = idx + H; jv = j < n; jj = np.where(jv, j, n - 1)
    same = jv & (dayv[jj] == dayv) & rthv[jj] & rthv
    hh = pd.Series(h[::-1]).rolling(H, min_periods=H).max().values[::-1]; ll = pd.Series(l[::-1]).rolling(H, min_periods=H).min().values[::-1]   # max/min of bars i..i+H-1
    fH = np.r_[hh[1:], np.nan]; fL = np.r_[ll[1:], np.nan]                                              # next H bars: i+1..i+H
    fC = np.where(jv, c[jj], np.nan); ad = np.abs(np.diff(c, prepend=c[0])); cs = np.cumsum(ad); path = np.where(jv, cs[jj] - cs, np.nan)
    X['RANGE'] = np.where(same, fH - fL, np.nan); X['RANGE_ATR'] = X.RANGE / X.atr; X['EFF'] = np.where(same & (path > 0), np.abs(fC - c) / path, np.nan)
    X['CONT'] = np.where(same, (fC - c) * X.dir.values, np.nan)
    pb = np.r_[np.full(H, np.nan), cs[H:] - cs[:-H]]; pn = np.r_[np.full(H, np.nan), np.abs(c[H:] - c[:-H])]
    X['PEFF'] = np.where(pb > 0, pn / pb, np.nan)                                                         # last hour's own efficiency (baseline)
    # RUN: in the DI direction, +2 ATR before -1 ATR, by the session close (RTH bars only)
    run = np.full(n, np.nan); rt = np.where(rthv)[0]; starts = {}
    for d_, g in pd.Series(rt, index=dayv[rt]).groupby(level=0): starts[d_] = g.values
    for d_, ii in starts.items():
        for p, i in enumerate(ii[:-1]):
            if not same[i] or not np.isfinite(atr[i]) or X.dir.values[i] == 0: continue
            dr = X.dir.values[i]; up = c[i] + dr * 2 * atr[i]; dn = c[i] - dr * atr[i]; res = 0.0
            for k in ii[p + 1:]:
                hit_up = (h[k] >= up) if dr > 0 else (l[k] <= up); hit_dn = (l[k] <= dn) if dr > 0 else (h[k] >= dn)
                if hit_dn: res = 0.0; break
                if hit_up: res = 1.0; break
            run[i] = res
    X['RUN'] = run
    return X[X.rth & same]
b5 = b[['open', 'high', 'low', 'close', 'day', 'rth']]
b15 = b5.resample('15min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', day='first', rth='first')).dropna(subset=['close'])
b15['rth'] = b15.rth.astype(bool)
ERA = lambda y: np.select([y <= 2017, y == 2018, y <= 2021, y <= 2023], ['14-17', '2018', '19-21', '22-23'], '24-26')
RES = {}
for tf, bars, H in (('5m', b5, 12), ('15m', b15, 4)):
    X = build(bars, H).dropna(subset=['ADXZ', 'ATRZ', 'RANGE', 'EFF', 'PEFF']); X['era'] = ERA(X.index.year); X['split'] = np.where(X.era == '19-21', 'train', np.where(X.era == '14-17', 'pre', 'test'))
    RES[tf] = X; print(f"\n================ {tf}: {len(X):,} RTH bars with a full next hour ({X.index[0]:%Y-%m-%d} -> {X.index[-1]:%Y-%m-%d}) ================")
    print(f"  corr ADXZ vs ATRZ {spearmanr(X.ADXZ, X.ATRZ)[0]:+.2f}, vs PEFF {spearmanr(X.ADXZ, X.PEFF)[0]:+.2f}, vs ADXZ1000 {spearmanr(X.ADXZ, X.ADXZ1000, nan_policy='omit')[0]:+.2f}")
    def partial(z, t, base):
        from numpy.linalg import lstsq
        r = lambda v: pd.Series(v).rank().values
        a, y, w = r(z), r(t), r(base); A = np.c_[np.ones(len(w)), w]
        ea = a - A @ lstsq(A, a, rcond=None)[0]; ey = y - A @ lstsq(A, y, rcond=None)[0]; return np.corrcoef(ea, ey)[0, 1]
    for read in ('ADXZ', 'ADXZ1000'):
        print(f"  --- {read}")
        for tg, base in (('RANGE_ATR', 'ATRZ'), ('RANGE', 'ATRZ'), ('EFF', 'PEFF'), ('CONT', None), ('RUN', None)):
            Y = X.dropna(subset=[read, tg]); rho = {g: spearmanr(Y[read][m], Y[tg][m])[0] for g, m in [('ALL', Y.index == Y.index), ('train', Y.split == 'train'), ('test', Y.split == 'test')] + [(e, Y.era == e) for e in ('14-17', '2018', '22-23', '24-26')]}
            pr = {g: partial(Y[read][m].values, Y[tg][m].values, Y[base][m].values) for g, m in (('train', Y.split == 'train'), ('test', Y.split == 'test'))} if base else {}
            sg = np.sign(rho['train']); te = [e for e in ('2018', '22-23', '24-26') if np.sign(rho[e]) == sg]
            ok = np.sign(rho['test']) == sg and len(te) >= 2 and (not base or (np.sign(pr['train']) == sg and np.sign(pr['test']) == sg))
            print(f"    {tg:9s} rho all {rho['ALL']:+.3f} | train {rho['train']:+.3f} test {rho['test']:+.3f} | 14-17 {rho['14-17']:+.3f} 2018 {rho['2018']:+.3f} 22-23 {rho['22-23']:+.3f} 24-26 {rho['24-26']:+.3f}"
                  + (f" | partial|{base} train {pr['train']:+.3f} test {pr['test']:+.3f}" if base else '') + (f" -> {'HELPS' if ok else 'no'}" if base else ' (info)'))
    q = X[X.split == 'train'].ADXZ.quantile([.2, .4, .6, .8]).values; X['Q'] = np.searchsorted(q, X.ADXZ.values) + 1
    print(f"  ADXZ quintile cuts (2019-21): {np.round(q, 2)}")
    for g, m in [('ALL', X.index == X.index), ('train', X.split == 'train'), ('test', X.split == 'test')] + [(e, X.era == e) for e in ('14-17', '2018', '19-21', '22-23', '24-26')]:
        Z = X[m]; G = Z.groupby('Q')
        print(f"    {g:6s} " + ' | '.join(f"Q{k} rng {G.RANGE.median()[k]:5.1f}pt ({G.RANGE_ATR.median()[k]:.1f}A) eff {G.EFF.mean()[k]:.2f} cont {G.CONT.mean()[k]:+5.1f} run {G.RUN.mean()[k]:.0%}" for k in range(1, 6)))
pd.to_pickle({k: v[['adx', 'dir', 'atr', 'ADXZ', 'ADXZ1000', 'ATRZ', 'RANGE', 'RANGE_ATR', 'EFF', 'PEFF', 'CONT', 'RUN', 'era', 'split']] for k, v in RES.items()}, '/home/claude/data808/r816.pkl')
