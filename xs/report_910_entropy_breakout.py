"""910 (declared in IDEOLOGY before results): HexTrade entropy breakout replication on NQ 5m RTH. Run from the repo root: python3 xs/report_910_entropy_breakout.py"""
import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore')
X = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); X = X[X.rth].sort_values('dt').reset_index(drop=True)
X = X[(X.m >= 570) & (X.m < 960)].reset_index(drop=True)
def entropy(r, w, bins):
    out = np.full(len(r), np.nan)
    for i in range(w, len(r)):
        x = r[i - w + 1:i + 1]; lo, hi = x.min(), x.max()
        if hi <= lo: out[i] = 0.0; continue
        c = np.bincount(np.minimum(((x - lo) / (hi - lo) * bins).astype(int), bins - 1), minlength=bins) / w
        c = c[c > 0]; out[i] = -(c * np.log(c)).sum() / np.log(bins)
    return out
seg = (X.sym != X.sym.shift()).cumsum(); X['seg'] = seg
X['r'] = np.log(X.close).groupby(seg).diff()
X['chH'] = X.groupby(seg).high.transform(lambda s: s.shift(1).rolling(40).max()); X['chL'] = X.groupby(seg).low.transform(lambda s: s.shift(1).rolling(40).min())
pc = X.groupby(seg).close.shift(1); tr = pd.concat([X.high - X.low, (X.high - pc).abs(), (X.low - pc).abs()], axis=1).max(axis=1)
X['atr'] = tr.groupby(seg).transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
for b in (5, 10, 20):
    X[f'H{b}'] = np.nan
    for g, idx in X.groupby('seg').groups.items():
        idx = np.asarray(idx); X.loc[idx, f'H{b}'] = entropy(X.r.values[idx], 40, b)
    print('entropy bins', b, 'median', round(X[f'H{b}'].median(), 3), 'share < 0.8', round((X[f'H{b}'] < .8).mean(), 3), flush=True)
O, H_, L_, C_, A_ = X.open.values, X.high.values, X.low.values, X.close.values, X.atr.values; day = X.day.values; segv = X.seg.values; n = len(X)
def run(filt, carry=False):
    """filt: boolean array of allowed entries. Returns trade list."""
    T = []; pos = 0; i = 41
    while i < n - 1:
        if pos == 0:
            if filt[i] and np.isfinite(X.chH.values[i]):
                if C_[i] > X.chH.values[i]: pos, ep, ei, ext = 1, C_[i], i, H_[i]
                elif C_[i] < X.chL.values[i]: pos, ep, ei, ext = -1, C_[i], i, L_[i]
            i += 1; continue
        j = i
        endday = (day[j] != day[j - 1]) if not carry else False
        if segv[j] != segv[ei]: endday = True                                     # never hold across a roll
        if endday: xp = C_[j - 1]; T.append((ei, j - 1, pos, (xp - ep) * pos)); pos = 0; continue
        stop = (ext - 2 * A_[j - 1]) if pos == 1 else (ext + 2 * A_[j - 1])
        if pos == 1:
            if O[j] <= stop: xp = O[j]
            elif L_[j] <= stop: xp = stop
            else: xp = None
            ext = max(ext, H_[j])
        else:
            if O[j] >= stop: xp = O[j]
            elif H_[j] >= stop: xp = stop
            else: xp = None
            ext = min(ext, L_[j])
        if xp is not None: T.append((ei, j, pos, (xp - ep) * pos)); pos = 0
        i += 1
    D = pd.DataFrame(T, columns=['ei', 'xi', 'side', 'pts']); D['pts'] -= .75; D['t'] = X.dt.values[D.ei]; return D
ERAS = ['14-17', '18-19', '20-21', '22', '23-24', '25-26']
def era(t): y = t.dt.year; return np.select([y <= 2017, y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:5], ERAS[5])
def summ(D, lab):
    D = D.copy(); D['era'] = era(D.t); y = D.t.dt.year; w = D.pts > 0; gp, gl = D.pts[w].sum(), -D.pts[~w].sum()
    tr, te = D[y.isin([2019, 2020, 2021])].pts, D[~y.isin([2019, 2020, 2021]) & (y >= 2018)].pts
    print(f"  {lab:34s} n {len(D):5d} win {w.mean():.1%} PF {gp / gl if gl else np.nan:.2f} pts/trade {D.pts.mean():+.2f} total {D.pts.sum():+8.0f} | train {tr.mean():+.2f} ({len(tr)}) test {te.mean():+.2f} ({len(te)}) | eras "
          + ' '.join(f"{e} {D[D.era == e].pts.mean():+.1f}" for e in ERAS) + f" | longs {D[D.side == 1].pts.mean():+.2f} shorts {D[D.side == -1].pts.mean():+.2f}")
    return D
RES = {}
for carry in (False, True):
    print(f"\n=== {'B: carried on RTH bars' if carry else 'A: flat at the 16:00 close'} (NQ points per contract, 0.75 pt round-turn cost)")
    for b in (10, 5, 20):
        Hb = X[f'H{b}'].values
        for lab, f in (('no filter', np.isfinite(Hb)), (f'H<0.8 (bins {b}) PUBLISHED' if b == 10 else f'H<0.8 (bins {b})', Hb < .8), (f'H>=0.8 (bins {b})', Hb >= .8)):
            if b != 10 and lab == 'no filter': continue
            RES[(carry, b, lab)] = summ(run(f, carry), lab)
    lo, hi = RES[(carry, 10, 'H<0.8 (bins 10) PUBLISHED')], RES[(carry, 10, 'H>=0.8 (bins 10)')]
    Z = pd.concat([lo.assign(L=1.0), hi.assign(L=0.0)]); Z['mon'] = Z.t.dt.strftime('%Y-%m'); r = sm.OLS(Z.pts, sm.add_constant(Z.L)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.mon)[0]})
    y = Z.t.dt.year; trm = y.isin([2019, 2020, 2021]); tem = ~trm & (y >= 2018)
    d = lambda m: Z[m & (Z.L == 1)].pts.mean() - Z[m & (Z.L == 0)].pts.mean()
    ok = r.tvalues['L'] >= 2 and d(trm) > 0 and d(tem) > 0 and lo[lo.t.dt.year.isin([2019, 2020, 2021])].pts.sum() > 0 and lo[~lo.t.dt.year.isin([2019, 2020, 2021]) & (lo.t.dt.year >= 2018)].pts.sum() > 0
    print(f"  ENTROPY FILTER (bins 10): H<0.8 minus H>=0.8 {r.params['L']:+.2f} pts/trade t {r.tvalues['L']:.2f} | train {d(trm):+.2f} test {d(tem):+.2f} -> {'PASS' if ok else 'fail'}")
