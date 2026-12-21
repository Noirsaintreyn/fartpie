"""818: the critique's fixes, rolling 2-year refits, time-of-day adjusted (IDEOLOGY 818)."""
import numpy as np, pandas as pd, warnings, time; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
from arch import arch_model
t0 = time.time()
b = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').drop_duplicates('dt').set_index('dt')
sc = (b.sym != b.sym.shift()).to_numpy(copy=True); sc[0] = False; gap = np.where(sc, b.open.values - b.close.shift().values, 0.0); adj = np.cumsum(gap[::-1])[::-1] - gap
for c in ('open', 'high', 'low', 'close'): b[c] = b[c] + adj
b['rawc'] = b.close - adj                                                     # unadjusted close for returns (no roll jumps: returns use adjusted diff / raw level)
def rma(x, n): return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().values
def dmi(h, l, c, n=14):
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); tr[0] = h[0] - l[0]
    up = np.r_[0, np.diff(h)]; dn = np.r_[0, -np.diff(l)]; pdm = np.where((up > dn) & (up > 0), up, 0.0); mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    atr = rma(tr, n); pdi = 100 * rma(pdm, n) / atr; mdi = 100 * rma(mdm, n) / atr; dx = 100 * np.abs(pdi - mdi) / np.where(pdi + mdi > 0, pdi + mdi, np.nan)
    return rma(np.nan_to_num(dx), n), np.sign(pdi - mdi)
def slot_z(s, n=20):
    sl = s.index.hour * 60 + s.index.minute; g = s.groupby(sl)
    return (s - g.transform(lambda v: v.shift(1).rolling(n, min_periods=15).mean())) / g.transform(lambda v: v.shift(1).rolling(n, min_periods=15).std())
def slot_med(s, n=20):
    sl = s.index.hour * 60 + s.index.minute; return s.groupby(sl).transform(lambda v: v.shift(1).rolling(n, min_periods=15).median())
def roll_gjr(u, years, name):
    """fit AR(1)+GJR(1,1,1)-t on the 2 years before Y, filter [Y-2, Y+1) with fixed params, keep Y. returns std_resid, cond vol"""
    sr = pd.Series(np.nan, index=u.index); cv = pd.Series(np.nan, index=u.index)
    for Y in years:
        trn = u[(u.index >= f'{Y-2}-01-01') & (u.index < f'{Y}-01-01')].dropna(); win = u[(u.index >= f'{Y-2}-01-01') & (u.index < f'{Y+1}-01-01')].dropna()
        if len(trn) < 5000: continue
        f = arch_model(trn, mean='AR', lags=1, vol='GARCH', p=1, o=1, q=1, dist='t', rescale=False).fit(disp='off', options=dict(maxiter=300))
        m = arch_model(win, mean='AR', lags=1, vol='GARCH', p=1, o=1, q=1, dist='t', rescale=False).fix(f.params.values)
        k = win.index >= f'{Y}-01-01'; sr[win.index[k]] = m.std_resid[k]; cv[win.index[k]] = m.conditional_volatility[k]
        if Y in (2016, 2019, 2022, 2025): print(f"    {name} {Y}: " + ', '.join(f"{a} {v:.3f}" for a, v in f.params.items()), flush=True)
    return sr, cv
def roll_ols(y, X, years):
    out = pd.Series(np.nan, index=y.index); sdv = pd.Series(np.nan, index=y.index); D = pd.concat([y.rename('y'), X], axis=1).dropna()
    for Y in years:
        T = D[(D.index >= f'{Y-2}-01-01') & (D.index < f'{Y}-01-01')]; A_ = D[(D.index >= f'{Y}-01-01') & (D.index < f'{Y+1}-01-01')]
        if len(T) < 5000 or not len(A_): continue
        M = np.c_[np.ones(len(T)), T.drop(columns='y').values]; beta = np.linalg.lstsq(M, T.y.values, rcond=None)[0]; sd = (T.y.values - M @ beta).std()
        out[A_.index] = A_.y.values - np.c_[np.ones(len(A_)), A_.drop(columns='y').values] @ beta; sdv[A_.index] = sd
    return out, sdv
YEARS = range(2016, 2027); R817 = pd.read_pickle('/home/claude/data808/r817.pkl'); OUT = {}
b5 = b[['open', 'high', 'low', 'close', 'rawc']]
b15 = b5.resample('15min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', rawc='last')).dropna(subset=['close'])
for tf, bars, H, DAY in (('5m', b5, 12, 276), ('15m', b15, 4, 92)):
    print(f"==== {tf} fits ({time.time() - t0:.0f}s)", flush=True)
    adx, dr = dmi(bars.high.values, bars.low.values, bars.close.values); A = pd.Series(adx, index=bars.index).clip(.5, 99.5); DIR = pd.Series(dr, index=bars.index)
    L = np.log(A / (100 - A))
    # HARL
    X = pd.DataFrame(dict(a=L.shift(H), b=L.shift(H).rolling(H).mean(), c=L.shift(2 * H).rolling(DAY).mean())); res, sdv = roll_ols(L, X, YEARS); HARL = slot_z(res / sdv)
    # GJRDL
    dL = L.diff(); dLs = dL / slot_med(dL.abs()); sr, _ = roll_gjr((dLs * 10).replace([np.inf, -np.inf], np.nan).clip(-200, 200), YEARS, 'GJR-t dL'); GJRDL = slot_z(sr)
    # TRENDZ: GJR-t vol of deseasonalised returns
    r = (bars.close.diff() / bars.rawc.shift(1)) * 1e4                                                 # bp
    seas = slot_med(r.abs()); u = (r / seas).replace([np.inf, -np.inf], np.nan).clip(-50, 50)
    _, cv = roll_gjr(u, YEARS, 'GJR-t returns'); sig_bp = cv * seas                                     # conditional vol in bp per bar
    move_bp = (bars.close - bars.close.shift(14)) / bars.rawc * 1e4; TRENDZ = slot_z(move_bp * DIR / np.sqrt((sig_bp ** 2).rolling(14).sum()))
    # HARRV: hourly RV in bp^2 (sum of H squared returns), forecast next hour
    rv = (r ** 2).rolling(H).sum(); Xr = pd.DataFrame(dict(a=np.log(rv), b=np.log(rv.rolling(DAY).mean()), c=np.log(rv.rolling(5 * DAY).mean())))
    yfwd = np.log(rv.shift(-H))
    Dh = pd.concat([yfwd.rename('y'), Xr], axis=1); fc = pd.Series(np.nan, index=rv.index)
    for Y in YEARS:
        T = Dh[(Dh.index >= f'{Y-2}-01-01') & (Dh.index < f'{Y}-01-01')].replace([np.inf, -np.inf], np.nan).dropna(); A_ = Xr[(Xr.index >= f'{Y}-01-01') & (Xr.index < f'{Y+1}-01-01')].replace([np.inf, -np.inf], np.nan).dropna()
        T = T[T.index < f'{Y}-01-01'] if len(T) else T
        T = T.iloc[:-H] if len(T) > H else T                                                              # the last hour of the fit window's target runs into Y
        if len(T) < 5000: continue
        M = np.c_[np.ones(len(T)), T[['a', 'b', 'c']].values]; beta = np.linalg.lstsq(M, T.y.values, rcond=None)[0]; fc[A_.index] = np.c_[np.ones(len(A_)), A_.values] @ beta
    HARRV = slot_z(fc)
    SLOPE = slot_z(A - A.rolling(12).mean())
    Z = R817[tf].copy()
    for nm, s in (('HARL', HARL), ('GJRDL', GJRDL), ('TRENDZ', TRENDZ), ('HARRV', HARRV), ('SLOPE', SLOPE)): Z[nm] = s.reindex(Z.index).values
    Z = Z[Z.index >= '2016-01-01']; Z['era'] = np.where(Z.era == '14-17', '16-17', Z.era); Z['split'] = np.where(Z.era == '19-21', 'train', np.where(Z.era == '16-17', 'pre', 'test')); OUT[tf] = Z
pd.to_pickle(OUT, '/home/claude/data808/r818.pkl')
def partial(z, t, base):
    r_ = lambda v: pd.Series(v).rank().values; a, y, w = r_(z), r_(t), r_(base); A_ = np.c_[np.ones(len(w)), w]
    ea = a - A_ @ np.linalg.lstsq(A_, a, rcond=None)[0]; ey = y - A_ @ np.linalg.lstsq(A_, y, rcond=None)[0]; return np.corrcoef(ea, ey)[0, 1]
ER = ('16-17', '2018', '22-23', '24-26')
for tf, X in OUT.items():
    print(f"\n================ {tf} ({time.time() - t0:.0f}s) ================")
    Y0 = X.dropna(subset=['HARL', 'GJRDL', 'TRENDZ', 'HARRV', 'SLOPE', 'ADXZ', 'ATRZ'])
    print('  corr with ADXZ / ATRZ: ' + ', '.join(f"{k} {spearmanr(Y0[k], Y0.ADXZ)[0]:+.2f}/{spearmanr(Y0[k], Y0.ATRZ)[0]:+.2f}" for k in ('HARL', 'GJRDL', 'TRENDZ', 'HARRV', 'SLOPE')))
    for read in ('HARL', 'GJRDL', 'TRENDZ', 'HARRV', 'SLOPE', 'ADXZ', 'ATRZ'):
        print(f"  --- {read}")
        for tg, base in (('REL', 'ATRZ'), ('EFF', 'PEFF'), ('CONT', None), ('RUN', None)):
            if read == base: continue
            Y = X.dropna(subset=[read, tg] + ([base] if base else []))
            G = [('train', Y.split == 'train'), ('test', Y.split == 'test')] + [(e, Y.era == e) for e in ER]
            rho = {g: spearmanr(Y[read][m], Y[tg][m])[0] for g, m in G}; sg = np.sign(rho['train']); te = [e for e in ('2018', '22-23', '24-26') if np.sign(rho[e]) == sg]
            ok = np.sign(rho['test']) == sg and len(te) >= 2 and min(abs(rho['train']), abs(rho['test'])) >= .05; extra = ''
            if base:
                pr = {g: partial(Y[read][m].values, Y[tg][m].values, Y[base][m].values) for g, m in G[:2]}; ok = ok and all(np.sign(pr[g]) == sg and abs(pr[g]) >= .03 for g in pr)
                extra = f" | partial|{base} {pr['train']:+.3f}/{pr['test']:+.3f}"
            elif read not in ('ADXZ', 'ATRZ'):
                rb = {g: spearmanr(Y.ADXZ[m], Y[tg][m], nan_policy='omit')[0] for g, m in G[:2]}; ok = ok and all(abs(rho[g]) > abs(rb[g]) for g in rb); extra = f" | ADXZ {rb['train']:+.3f}/{rb['test']:+.3f}"
            print(f"    {tg:4s} rho train {rho['train']:+.3f} test {rho['test']:+.3f} | " + ' '.join(f"{e} {rho[e]:+.3f}" for e in ER) + extra + ('' if read in ('ADXZ', 'ATRZ') else f" -> {'HELPS' if ok else 'no'}"))
        Z = X.dropna(subset=[read, 'REL']); q = Z[Z.split == 'train'][read].quantile([.2, .4, .6, .8]).values; Z = Z[Z.split == 'test']; k = np.searchsorted(q, Z[read].values) + 1
        print(f"    test-years fifths: " + ' | '.join(f"Q{i} rel {Z.REL[k == i].median():.2f}x eff {Z.EFF[k == i].mean():.3f} cont {Z.CONT[k == i].mean():+.1f} run {Z.RUN[k == i].mean():.1%}" for i in range(1, 6)))
