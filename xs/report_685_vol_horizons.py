"""Report 685 (declared in IDEOLOGY.md 685): how forecastable is realized vol over the next 1 / 5 / 21 days, for every vol model tested so far."""
import numpy as np, pandas as pd, warnings, yfinance as yf
from arch import arch_model
warnings.filterwarnings('ignore')
MAIN = '/home/claude/wt_main/live_data/'; NAMES = ['AAPL', 'AMD', 'MSFT', 'NVDA', 'QQQ']; H = (1, 5, 21)
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
VIX = yf.download(['^VIX', '^VXN'], start='2017-01-01', progress=False, auto_adjust=False)['Close']; VIX.index = pd.to_datetime(VIX.index).tz_localize(None)
rows = []
for tk in NAMES:
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; q = q[~q.index.duplicated()].sort_index()
    g = q.groupby(q.index.normalize())
    D = pd.DataFrame(dict(o=g.open.first(), h=g.high.max(), l=g.low.min(), c=g.close.last(), n=g.close.size()))
    intra = q.groupby(q.index.normalize()).apply(lambda x: float(np.sum(np.diff(np.log(np.r_[x.open.values[0], x.close.values])) ** 2)))
    D = D[D.n >= 20].copy(); D['ri'] = intra.reindex(D.index); D['on'] = np.log(D.o / D.c.shift()); D['cc'] = np.log(D.c / D.c.shift())
    D['RV'] = D.ri + D.on.fillna(0) ** 2; D = D.iloc[1:].copy()
    ho, lo, co = np.log(D.h / D.o), np.log(D.l / D.o), np.log(D.c / D.o)
    F = pd.DataFrame(index=D.index)
    for hh in H:
        F[f'Y{hh}'] = np.log(np.sqrt(D.RV[::-1].rolling(hh).sum()[::-1].shift(-1) * 252 / hh))                 # next hh days
        F[f'RVpast{hh}'] = np.log(np.sqrt(D.RV.rolling(hh).sum() * 252 / hh))
    F['CC10'] = np.log(D.cc.rolling(10).std() * np.sqrt(252)); F['CC21'] = np.log(D.cc.rolling(21).std() * np.sqrt(252))
    tr = np.maximum(D.h - D.l, np.maximum((D.h - D.c.shift()).abs(), (D.l - D.c.shift()).abs())); F['ATRP'] = np.log(tr.ewm(alpha=1 / 14, adjust=False).mean() / D.c)
    F['PK20'] = np.log(np.sqrt((np.log(D.h / D.l) ** 2 / (4 * np.log(2))).rolling(20).mean() * 252))
    F['GK20'] = np.log(np.sqrt((0.5 * np.log(D.h / D.l) ** 2 - (2 * np.log(2) - 1) * co ** 2).rolling(20).mean().clip(lower=1e-10) * 252))
    rs = ho * (ho - co) + lo * (lo - co); F['RS20'] = np.log(np.sqrt(rs.rolling(20).mean().clip(lower=1e-10) * 252))
    for w in (5, 20):
        k = 0.34 / (1.34 + (w + 1) / (w - 1)); yz = D.on.rolling(w).var() + k * co.rolling(w).var() + (1 - k) * rs.rolling(w).mean()
        F[f'YZ{w}'] = np.log(np.sqrt(yz.clip(lower=1e-10) * 252))
    F['EWMA'] = np.log(np.sqrt((D.cc ** 2).ewm(alpha=0.06, adjust=False).mean() * 252))
    F['Hd'] = np.log(np.sqrt(D.RV * 252)); F['Hw'] = np.log(np.sqrt(D.RV.rolling(5).mean() * 252)); F['Hm'] = np.log(np.sqrt(D.RV.rolling(22).mean() * 252))
    # GARCH / GJR fit on 2019-21, then filtered over the whole sample with fixed parameters
    r = (D.cc * 100).dropna(); trn = r[(r.index.year >= 2019) & (r.index.year <= 2021)]
    for nm, o in (('GARCH', 0), ('GJR', 1)):
        p = arch_model(trn, vol='GARCH', p=1, o=o, q=1, mean='Constant', dist='t').fit(disp='off').params
        res = arch_model(r, vol='GARCH', p=1, o=o, q=1, mean='Constant', dist='t').fix(p); s2 = res.conditional_volatility ** 2
        om, a, b = p['omega'], p['alpha[1]'], p['beta[1]']; gm = p['gamma[1]'] if o else 0.0; pers = a + gm / 2 + b; lr = om / (1 - pers)
        eps = (r - p['mu']); s2n = om + (a + gm * (eps < 0)) * eps ** 2 + b * s2        # sigma^2 for t+1 known at close t
        for hh in H:
            tot = sum(lr + pers ** (k - 1) * (s2n - lr) for k in range(1, hh + 1)); F[f'{nm}{hh}'] = np.log(np.sqrt(tot.clip(lower=1e-8) / 1e4 * 252 / hh)).reindex(F.index)
    try:
        G = pd.read_csv(f'{MAIN}gex/{tk}.csv', parse_dates=['date']).set_index('date'); F['IV'] = np.log(G.atm_iv.where(G.atm_iv > 0)).reindex(F.index)
    except FileNotFoundError: F['IV'] = np.nan
    F['VIX'] = np.log(VIX['^VXN' if tk == 'QQQ' else '^VIX'] / 100).reindex(F.index)
    F['tk'] = tk; rows.append(F)
X = pd.concat(rows).replace([np.inf, -np.inf], np.nan); X['y'] = X.index.year; TR = X.y.between(2019, 2021)
def score(cols, h, sub=None):
    Z = X if sub is None else X[sub]; Z = Z.dropna(subset=cols + [f'Y{h}'])
    a, b = Z[Z.y.between(2019, 2021)], Z[~Z.y.between(2019, 2021)]
    if len(a) < 200 or len(b) < 200: return None
    A = np.c_[np.ones(len(a)), a[cols].values]; beta = np.linalg.lstsq(A, a[f'Y{h}'].values, rcond=None)[0]
    pred = np.c_[np.ones(len(b)), b[cols].values] @ beta; y = b[f'Y{h}'].values
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2); miss = np.median(np.abs(np.exp(pred - y) - 1))
    er = {}
    for e, f in ERAS:
        m = f(b.y.values)
        if m.sum() > 100: er[e] = 1 - np.sum((y[m] - pred[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)
    return r2, miss, len(b), er
MODELS = [('Realized vol, last h days', lambda h: [f'RVpast{h}']), ('Close-to-close 10d', lambda h: ['CC10']), ('Close-to-close 21d', lambda h: ['CC21']), ('ATRP (ATR14)', lambda h: ['ATRP']),
          ('Parkinson 20d', lambda h: ['PK20']), ('Garman-Klass 20d', lambda h: ['GK20']), ('Rogers-Satchell 20d', lambda h: ['RS20']), ('Yang-Zhang 5d', lambda h: ['YZ5']), ('Yang-Zhang 20d', lambda h: ['YZ20']),
          ('EWMA .94', lambda h: ['EWMA']), ('GARCH(1,1)', lambda h: [f'GARCH{h}']), ('GJR-GARCH', lambda h: [f'GJR{h}']), ('HAR-RV', lambda h: ['Hd', 'Hw', 'Hm']), ('VIX / VXN', lambda h: ['VIX']), ('HAR + VIX', lambda h: ['Hd', 'Hw', 'Hm', 'VIX'])]
print(f"{len(X)} name-days, {X.index.min():%Y-%m} -> {X.index.max():%Y-%m}; out-of-sample on 2018 + 2022+ (fit 2019-21)\n")
print(f"{'model':28s}" + ''.join(f"| {h:>2}d R2   miss " for h in H))
best = {}
for nm, f in MODELS:
    out = [score(f(h), h) for h in H]
    print(f"{nm:28s}" + ''.join(f"| {o[0]:6.3f} {o[1]:5.0%} " if o else '|   n/a        ' for o in out))
    for h, o in zip(H, out):
        if o and (h not in best or o[0] > best[h][1][0]): best[h] = (nm, o)
IVS = X.IV.notna()
print('\nImplied-vol subset (AAPL AMD NVDA QQQ, to 2025-12):')
for nm, cols in (('HAR-RV (same subset)', ['Hd', 'Hw', 'Hm']), ('ATM implied vol', ['IV']), ('HAR + IV', ['Hd', 'Hw', 'Hm', 'IV'])):
    out = [score(cols, h, IVS) for h in H]
    print(f"{nm:28s}" + ''.join(f"| {o[0]:6.3f} {o[1]:5.0%} " if o else '|   n/a        ' for o in out))
print('\nbest model per horizon, R2 by era (test eras only):')
for h in H:
    nm, o = best[h]; print(f"  {h:>2}d {nm}: R2 {o[0]:.3f}, typical miss {o[1]:.0%}, n {o[2]} | " + ' '.join(f"{e} {v:.3f}" for e, v in o[3].items()))
print('\nper name, HAR-RV R2 1d / 5d / 21d:')
for tk in NAMES: print(f"  {tk}: " + ' / '.join(f"{score(['Hd', 'Hw', 'Hm'], h, X.tk == tk)[0]:.3f}" for h in H))
