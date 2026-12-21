"""817: HAR and GJR-GARCH z-scores on the ADX(14) line (IDEOLOGY 817)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
from arch import arch_model
b = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').drop_duplicates('dt').set_index('dt')
sc = (b.sym != b.sym.shift()).to_numpy(copy=True); sc[0] = False; gap = np.where(sc, b.open.values - b.close.shift().values, 0.0); adj = np.cumsum(gap[::-1])[::-1] - gap
for c in ('open', 'high', 'low', 'close'): b[c] = b[c] + adj
def rma(x, n): return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().values
def adx14(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); tr[0] = h[0] - l[0]
    up = np.r_[0, np.diff(h)]; dn = np.r_[0, -np.diff(l)]; pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = rma(tr, n); pdi = 100 * rma(pdm, n) / atr; mdi = 100 * rma(mdm, n) / atr; dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan)
    return rma(np.nan_to_num(dx), n)
b5 = b[['open', 'high', 'low', 'close']]
b15 = b5.resample('15min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close'])
R816 = pd.read_pickle('/home/claude/data808/r816.pkl'); OUT = {}
for tf, bars, H, DAY in (('5m', b5, 12, 276), ('15m', b15, 4, 92)):
    A = pd.Series(adx14(bars.high.values, bars.low.values, bars.close.values), index=bars.index).iloc[200:]
    tr = (A.index >= '2019-01-01') & (A.index < '2022-01-01')
    # ---- HAR surprise
    lag = A.shift(H); mh = A.shift(H).rolling(H).mean(); md = A.shift(H + H).rolling(DAY).mean()
    D = pd.DataFrame(dict(y=A, a=lag, b=mh, c=md)).dropna(); T = D[tr[A.index.get_indexer(D.index)]]
    Xm = np.c_[np.ones(len(T)), T.a, T.b, T.c]; beta = np.linalg.lstsq(Xm, T.y.values, rcond=None)[0]; res = T.y.values - Xm @ beta; sd = res.std()
    F = beta[0] + beta[1] * D.a + beta[2] * D.b + beta[3] * D.c; HARZ = ((D.y - F) / sd).reindex(A.index)
    print(f"{tf} HAR on ADX: beta {np.round(beta, 3)}, train resid sd {sd:.2f} ADX pts, train R2 {1 - res.var() / T.y.var():.3f}")
    # ---- GJR on dADX
    dA = (A.diff() * 10).dropna(); am = arch_model(dA[tr[A.index.get_indexer(dA.index)]], mean='AR', lags=1, vol='GARCH', p=1, o=1, q=1, dist='normal', rescale=False)
    fit = am.fit(disp='off'); print(f"{tf} GJR on dADX params: " + ', '.join(f"{k} {v:.4f}" for k, v in fit.params.items()))
    full = arch_model(dA, mean='AR', lags=1, vol='GARCH', p=1, o=1, q=1, dist='normal', rescale=False).fix(fit.params.values)
    GJRZ = pd.Series(full.std_resid, index=dA.index).reindex(A.index)
    X = R816[tf].copy(); X['HARZ'] = HARZ.reindex(X.index).values; X['GJRZ'] = GJRZ.reindex(X.index).values
    X['slot'] = X.index.hour * 60 + X.index.minute; X['NORM'] = X.groupby('slot').RANGE.transform(lambda s: s.shift(1).rolling(20, min_periods=15).median()); X['REL'] = X.RANGE / X.NORM
    OUT[tf] = X
pd.to_pickle(OUT, '/home/claude/data808/r817.pkl')
def partial(z, t, base):
    r = lambda v: pd.Series(v).rank().values; a, y, w = r(z), r(t), r(base); A_ = np.c_[np.ones(len(w)), w]
    ea = a - A_ @ np.linalg.lstsq(A_, a, rcond=None)[0]; ey = y - A_ @ np.linalg.lstsq(A_, y, rcond=None)[0]; return np.corrcoef(ea, ey)[0, 1]
for tf, X in OUT.items():
    print(f"\n================ {tf} ================")
    Y0 = X.dropna(subset=['HARZ', 'GJRZ', 'ADXZ']); print(f"  corr: HARZ~ADXZ {spearmanr(Y0.HARZ, Y0.ADXZ)[0]:+.2f}, GJRZ~ADXZ {spearmanr(Y0.GJRZ, Y0.ADXZ)[0]:+.2f}, HARZ~GJRZ {spearmanr(Y0.HARZ, Y0.GJRZ)[0]:+.2f}, HARZ~ATRZ {spearmanr(Y0.HARZ, Y0.ATRZ)[0]:+.2f}")
    for read in ('HARZ', 'GJRZ', 'ADXZ'):
        print(f"  --- {read}")
        for tg, base in (('REL', 'ATRZ'), ('EFF', 'PEFF'), ('CONT', None), ('RUN', None)):
            Y = X.dropna(subset=[read, tg] + ([base] if base else []))
            G = [('train', Y.split == 'train'), ('test', Y.split == 'test')] + [(e, Y.era == e) for e in ('14-17', '2018', '22-23', '24-26')]
            rho = {g: spearmanr(Y[read][m], Y[tg][m])[0] for g, m in G}; sg = np.sign(rho['train']); te = [e for e in ('2018', '22-23', '24-26') if np.sign(rho[e]) == sg]
            ok = np.sign(rho['test']) == sg and len(te) >= 2 and min(abs(rho['train']), abs(rho['test'])) >= .05
            extra = ''
            if base:
                pr = {g: partial(Y[read][m].values, Y[tg][m].values, Y[base][m].values) for g, m in G[:2]}; ok = ok and all(np.sign(pr[g]) == sg and abs(pr[g]) >= .03 for g in pr)
                extra = f" | partial|{base} train {pr['train']:+.3f} test {pr['test']:+.3f}"
            elif read != 'ADXZ':
                rb = {g: spearmanr(Y.ADXZ[m], Y[tg][m], nan_policy='omit')[0] for g, m in G[:2]}; ok = ok and all(abs(rho[g]) > abs(rb[g]) for g in rb)
                extra = f" | ADXZ train {rb['train']:+.3f} test {rb['test']:+.3f}"
            print(f"    {tg:4s} rho train {rho['train']:+.3f} test {rho['test']:+.3f} | 14-17 {rho['14-17']:+.3f} 2018 {rho['2018']:+.3f} 22-23 {rho['22-23']:+.3f} 24-26 {rho['24-26']:+.3f}{extra}" + ('' if read == 'ADXZ' else f" -> {'HELPS' if ok else 'no'}"))
        Z = X.dropna(subset=[read, 'REL']); q = Z[Z.split == 'train'][read].quantile([.2, .4, .6, .8]).values; Z = Z[Z.split == 'test']; k = np.searchsorted(q, Z[read].values) + 1
        print(f"    test-years fifths: " + ' | '.join(f"Q{i} rel {Z.REL[k == i].median():.2f}x eff {Z.EFF[k == i].mean():.3f} cont {Z.CONT[k == i].mean():+.1f}pt run {Z.RUN[k == i].mean():.1%}" for i in range(1, 6)))
