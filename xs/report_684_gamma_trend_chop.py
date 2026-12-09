"""Report 684 (declared in IDEOLOGY.md 684): prior-close dealer gamma (Theta profiles) vs trend / chop on the next RTH session."""
import pickle, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore')
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; MAIN = '/home/claude/wt_main/live_data/'
U = 'AAPL ADBE AMD AMZN CAT COST GOOGL IBM JPM META MSFT NVDA ORCL TSLA UNH'.split()
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
RAW = pd.read_pickle(SP + 'ext/daily660.pkl'); rows = []
for tk in U:
    P = pickle.load(open(SP + f'gprof/{tk}.pkl', 'rb')); G = pd.Series({d: float(v[2].sum()) for d, v in P.items()}).sort_index()
    rank = G.rolling(253, min_periods=121).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)
    q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']).copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs())); atr = tr.ewm(alpha=1 / 14, adjust=False).mean().shift(1)
    d = pd.DataFrame(dict(tk=tk, G=G, RANK=rank)).join(pd.DataFrame(dict(BODY=(q.close - q.open).abs() / (q.high - q.low), RANGE=(q.high - q.low) / atr, UP=(q.close > q.open).astype(float))), how='inner')
    rows.append(d.rename_axis('day').reset_index())
D = pd.concat(rows, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna(subset=['BODY', 'RANGE']); D['NEG'] = (D.G < 0).astype(float); D['y'] = D.day.dt.year
# intraday efficiency + autocorrelation, 4 names
I = []
for tk in ('AAPL', 'AMD', 'MSFT', 'NVDA'):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; q = q[~q.index.duplicated()].sort_index()
    for day, x in q.groupby(q.index.normalize()):
        if len(x) < 20: continue
        c = np.r_[x.open.values[0], x.close.values]; r = np.diff(np.log(c)); path = np.abs(np.diff(c)).sum()
        I.append(dict(tk=tk, day=day, ER=abs(c[-1] - c[0]) / path if path > 0 else np.nan, AC=pd.Series(r).autocorr(1)))
D = D.merge(pd.DataFrame(I), on=['tk', 'day'], how='left')
def cl(z, col, ind):
    z = z[z[col].notna() & z[ind].notna()]
    if (z[ind] == 1).sum() < 30 or (z[ind] == 0).sum() < 30: return np.nan, np.nan, 0
    m = sm.OLS(z[col].values, sm.add_constant(z[ind].values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.day)[0]}); return m.params[1], m.tvalues[1], len(z)
D['LOW'] = np.where(D.RANK <= 1 / 3, 1.0, np.where(D.RANK >= 2 / 3, 0.0, np.nan))
print(f"{len(D)} name-days, {D.tk.nunique()} names, {D.day.min():%Y-%m} -> {D.day.max():%Y-%m}; negative total gamma on {D.NEG.mean():.0%} of days; 15m measures on {D.ER.notna().sum()} name-days")
res = {}
for ind, lab in (('NEG', 'negative minus positive gamma days'), ('LOW', 'bottom minus top third of own gamma rank')):
    print(f"\n{lab}:")
    for col in ('BODY', 'ER', 'AC', 'RANGE'):
        s = D[D[ind].notna() & D[col].notna()]; a = cl(D, col, ind); tr = cl(D[D.y.between(2019, 2021)], col, ind); te = cl(D[~D.y.between(2019, 2021)], col, ind)
        er = [cl(D[f(D.y)], col, ind)[0] for _, f in ERAS]
        print(f"  {col:5s} mean {s[s[ind] == 1][col].mean():.3f} vs {s[s[ind] == 0][col].mean():.3f} | diff {a[0]:+.3f} [t {a[1]:+.1f}] | train {tr[0]:+.3f} [t {tr[1]:+.1f}] | test {te[0]:+.3f} [t {te[1]:+.1f}] | eras " + ' '.join(f'{e:+.3f}' for e in er))
        res[(ind, col)] = (tr, te, er)
    print('  by name BODY diff: ' + ' '.join(f"{tk} {cl(D[D.tk == tk], 'BODY', ind)[0]:+.3f}" for tk in U if (D.tk == tk).sum() > 300))
# day types: share of 'trend days' (BODY >= 0.7) and 'chop days' (BODY <= 0.2)
for ind in ('NEG',):
    s1, s0 = D[D[ind] == 1], D[D[ind] == 0]
    print(f"\nday types: trend day (body >= 70% of range) {np.mean(s1.BODY >= .7):.1%} on negative-gamma days vs {np.mean(s0.BODY >= .7):.1%} positive | chop day (body <= 20%) {np.mean(s1.BODY <= .2):.1%} vs {np.mean(s0.BODY <= .2):.1%}")
    print(f"  up days among trend days: negative gamma {s1[s1.BODY >= .7].UP.mean():.0%} vs positive {s0[s0.BODY >= .7].UP.mean():.0%} | all days up: {s1.UP.mean():.0%} vs {s0.UP.mean():.0%}")
ok = all(res[('NEG', c)][1][0] > 0 and res[('NEG', c)][1][1] >= 3 and res[('NEG', c)][0][0] > 0 and sum(e > 0 for e in res[('NEG', c)][2] if e == e) >= 3 for c in ('BODY', 'ER'))
print(f"\nPASS = {ok}")
D.to_pickle(SP + 'ext/e684.pkl')
