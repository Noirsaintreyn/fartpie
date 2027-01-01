"""976 (declared): ADX(14) and Gann angles on the tree."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM, report_971_audit as A71
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
T = pd.read_pickle('/home/claude/data938/t974c.pkl').reset_index(drop=True)
def adx(X, n=14):
    h, l, c = X.high, X.low, X.close; pc = c.shift(); up, dn = h.diff(), -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0); tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    w = lambda s: pd.Series(s, index=X.index).ewm(alpha=1 / n, adjust=False).mean(); atr = w(tr); pdi = 100 * w(pdm) / atr; mdi = 100 * w(mdm) / atr
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi); return w(dx), pdi, mdi, atr
def gann(X, atr):
    h, l, c = X.high.values, X.low.values, X.close.values; n = len(X); out = np.full(n, np.nan); d = 0; up_run = dn_run = 0; lo_i = 0; anchor = None
    for i in range(1, n):
        up_run = up_run + 1 if h[i] > h[i - 1] else 0; dn_run = dn_run + 1 if l[i] < l[i - 1] else 0
        if d <= 0:
            if l[i] <= l[lo_i]: lo_i = i
            if up_run >= 2 and d != 1: d = 1; anchor = lo_i
        if d >= 0 and dn_run >= 2 and d != -1: d = -1; lo_i = i
        if anchor is not None and i > anchor and np.isfinite(atr[anchor]) and atr[anchor] > 0: out[i] = (c[i] - l[anchor]) / (atr[anchor] * (i - anchor))
    return out
cols = {k: np.full(len(T), np.nan) for k in ('adxD', 'adxD_on', 'adx4_on', 'gann')}
for tk, g in T.groupby('tk'):
    L = SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]); HT = M.htf_frames(L, ('4h', 'D'))
    D, X4 = HT['D'], HT['4h']; aD, pD, mD, atD = adx(D); a4, p4, m4, _ = adx(X4); gD = gann(D, atD.values)
    iD = np.searchsorted(D.index.values, g.t.values, side='right') - 2; i4 = np.searchsorted(X4.index.values, g.t.values, side='right') - 2
    for k_, (i, r) in enumerate(g.iterrows()):
        a, b = iD[k_], i4[k_]
        if a >= 30: cols['adxD'][i] = aD.iat[a]; cols['adxD_on'][i] = float(aD.iat[a] >= 25 and pD.iat[a] > mD.iat[a]); cols['gann'][i] = gD[a]
        if b >= 30: cols['adx4_on'][i] = float(a4.iat[b] >= 25 and p4.iat[b] > m4.iat[b])
for k, v in cols.items(): T[k] = v
TR = T.yr.between(2019, 2021); T['ADX_D'] = T.adxD_on; T['ADX_4h'] = T.adx4_on; T['ADX_hi'] = np.where(T.adxD.notna(), (T.adxD > T.loc[TR, 'adxD'].quantile(.8)).astype(float), np.nan)
T['GANN'] = np.where(T.gann.notna(), (T.gann >= .5).astype(float), np.nan)
def st(g): return ((g.ret_X1 > 0).mean(), g.peak_X1.median(), lr(g.ret_X1).mean(), (g.ret_X1 <= BIG).mean(), len(g))
def fs(s): return f"win {s[0]:4.0%} peak {s[1]:+6.2%} log {s[2]:+6.2%} big {s[3]:5.1%} (n {s[4]:5d})"
qb = np.quantile(T.dl_4h.dropna(), [0, .2, .4, .6, .8, 1])
print(f"976 ADX(14) / GANN ANGLES on {len(T):,} tree trades (X1). Base: {fs(st(T))}")
for c in ('ADX_D', 'ADX_4h', 'ADX_hi', 'GANN'):
    K = T[T[c].notna()].reset_index(drop=True); f = K[c] == 1
    for sign, lab in ((1, 'as a TAKE (flagged better)'), (-1, 'as a SKIP (flagged worse)')):
        better = (lambda a, b: a[0] > b[0] and a[1] > b[1] and a[2] > b[2]) if sign == 1 else (lambda a, b: a[0] < b[0] and a[1] < b[1] and a[2] < b[2])
        per = [better(st(K[f & (K.per == p)]), st(K[~f & (K.per == p)])) for p in ('2018-21', '2022+')]
        ne = sum(better(st(g[g[c] == 1]), st(g[g[c] == 0])) for e, g in K.groupby('era', observed=True) if (g[c] == 1).sum() >= 30)
        nb = sum(better(st(K[f & (K.dl_4h >= qb[i]) & (K.dl_4h <= qb[i + 1])]), st(K[~f & (K.dl_4h >= qb[i]) & (K.dl_4h <= qb[i + 1])])) for i in range(5))
        z = [A71.maxT_std(v, K.wk.values, f.values[:, None], np.ones((len(K), 1), bool), np.array([float(sign)]), nperm=500) for v in (K.ret_X1.values.astype(float), (K.ret_X1 > 0).values.astype(float))]
        pr, pw = z[0][3][0], z[1][3][0]; v = all(per) and ne >= 4 and nb >= 4 and pr < .05 and pw < .05
        if sign == 1 or v or (sum(per) == 2):
            print(f"  {c:7s} {lab}: flags {f.mean():.0%} -> {'PASS' if v else 'fail'} (periods {sum(per)}/2, eras {ne}/5, stop buckets {nb}/5, mood-neutral p ret {pr:.3f} / win {pw:.3f})\n"
                  + '\n'.join(f"      {p}: flagged {fs(st(K[f & (K.per == p)]))} | rest {fs(st(K[~f & (K.per == p)]))}" for p in ('2018-21', '2022+')))
