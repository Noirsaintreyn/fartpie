"""864: vol-control fund flow into the close on SPY, NQ futures and the large caps (IDEOLOGY 864)."""
import glob, numpy as np, pandas as pd, warnings, yfinance as yf; warnings.filterwarnings('ignore')
import statsmodels.api as sm
def ywd(tk, start='1999-01-01'):
    y = yf.Ticker(tk).history(start=start, interval='1d', auto_adjust=False); y.index = y.index.tz_localize(None).normalize(); return y.Close
def flow_frame(px_close):                                  # daily index closes -> K_t, K_{t-1} (vol lagged two days)
    r = np.log(px_close).diff(); v1 = (r ** 2).ewm(alpha=.06, adjust=False).mean(); v2 = (r ** 2).ewm(alpha=.03, adjust=False).mean()
    sig = np.sqrt(252 * np.maximum(v1, v2)); K = np.minimum(1.5, .10 / sig)
    return pd.DataFrame({'K': K.shift(2), 'Kp': K.shift(3)})          # K for day t uses vol through t-2; yesterday's K uses vol through t-3
SPX, NDX = flow_frame(ywd('^GSPC')), flow_frame(ywd('^NDX'))
def yint(tk, interval):
    y = yf.Ticker(tk).history(period='60d', interval=interval, prepost=False); y.index = y.index.tz_convert('America/New_York').tz_localize(None); return y.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
def lse15(tk):
    f = glob.glob(f'/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/{tk}_15m_*.parquet')
    if not f: return None
    x = pd.read_parquet(f[0]); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    return x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]
def points(b, step):
    """bars (bar-start index) -> per day: close at 15:00, 15:30, 16:00, 10:00, from the bar that ENDS at that time"""
    b = b[(b.index.time >= pd.Timestamp('09:30').time()) & (b.index.time < pd.Timestamp('16:00').time())]
    end = b.index + pd.Timedelta(minutes=step); day = b.index.normalize(); t = end.time
    P = pd.DataFrame({'day': day, 't': [x.strftime('%H:%M') for x in t], 'c': b.close.values})
    P = P[P.t.isin(['10:00', '15:00', '15:30', '16:00'])].pivot_table(index='day', columns='t', values='c', aggfunc='last')
    return P.dropna(subset=['15:00', '15:30', '16:00'])
def frame(P, FF):
    D = P.copy(); D['pc'] = D['16:00'].shift(1); D['n10'] = D['10:00'].shift(-1)
    D = D.join(FF, how='left'); D['r1530'] = D['15:30'] / D.pc - 1; D['r1500'] = D['15:00'] / D.pc - 1; D['r1600'] = D['16:00'] / D.pc - 1
    for w, r in (('30', 'r1530'), ('60', 'r1500'), ('on', 'r1600')): D[f'flow{w}'] = D.K * (1 + D.Kp * D[r]) - D.Kp * (1 + D[r])
    D['y30'] = (D['16:00'] / D['15:30'] - 1) * 1e4; D['y60'] = (D['16:00'] / D['15:00'] - 1) * 1e4; D['yon'] = (D.n10 / D['16:00'] - 1) * 1e4
    D['yr'] = D.index.year; return D.dropna(subset=['K', 'Kp', 'pc'])
ERA = lambda y: np.select([y <= 2017, y <= 2019, y == 2020, y == 2021, y == 2022, y <= 2024], ['14-17', '18-19', '2020', '2021', '2022', '23-24'], '25-26')
def reg(D, w):
    X = D[[f'flow{w}', {'30': 'r1530', '60': 'r1500', 'on': 'r1600'}[w]]].values * np.array([1e4, 1e4]); y = D[f'y{w}'].values; ok = np.isfinite(X).all(1) & np.isfinite(y)
    if ok.sum() < 60: return np.nan, np.nan, ok.sum()
    m = sm.OLS(y[ok], sm.add_constant(X[ok])).fit(cov_type='HAC', cov_kwds={'maxlags': 5}); return m.params[1], m.tvalues[1], ok.sum()
def report(name, D, cost_bp, pts_mult=None):
    print(f"\n== {name}: {len(D):,} days {D.index.min():%Y-%m} -> {D.index.max():%Y-%m}")
    for w, lab in (('30', 'last 30 min (flow at 15:30)'), ('60', 'last hour (flow at 15:00)'), ('on', 'next morning 16:00 -> 10:00')):
        b, t, n = reg(D, w); row = f"   {lab:30s} all t {t:+.2f} (n {n:,})"
        E = D.assign(era=ERA(D.yr)); row += ' | ' + ' '.join(f"{e} {reg(g, w)[1]:+.1f}" for e, g in E.groupby('era'))
        tr, te = D[D.yr.between(2019, 2021)], D[~D.yr.between(2019, 2021)]
        row += f" | train 19-21 t {reg(tr, w)[1]:+.2f}, test 18+22+ t {reg(te, w)[1]:+.2f}"
        print(row)
    for w in ('30',):
        f = D[f'flow{w}']; lo, hi = f.quantile(.1), f.quantile(.9); ext = D[(f <= lo) | (f >= hi)].copy(); ext['dirret'] = np.sign(ext[f'flow{w}']) * ext[f'y{w}'] - cost_bp
        e = ext.assign(era=ERA(ext.yr)); te = ext[~ext.yr.between(2019, 2021)]
        pts = f" | per NQ contract {(np.sign(ext[f'flow{w}']) * (ext['16:00'] - ext['15:30'])).mean() - .75:+.2f} pts net" if pts_mult else ''
        print(f"   tradable? top/bottom 10% flow days, 15:30 -> 16:00 in the flow's direction, net of {cost_bp} bp: {ext.dirret.mean():+.2f} bp (n {len(ext)}, win {(ext.dirret > 0).mean():.0%}){pts}"
              f" | test years {te.dirret.mean():+.2f} bp | by era " + ' '.join(f"{k} {g.dirret.mean():+.1f}" for k, g in e.groupby('era')))
        print(f"   sells (bottom 10%): {ext[ext[f'flow{w}'] < 0][f'y{w}'].mean():+.2f} bp raw | buys (top 10%): {ext[ext[f'flow{w}'] > 0][f'y{w}'].mean():+.2f} bp raw")
# (1) SPY
spy = lse15('SPY'); spy = pd.concat([spy, yint('SPY', '15m')]); spy = spy[~spy.index.duplicated(keep='last')].sort_index()
DS = frame(points(spy, 15), SPX); report('SPY (S&P flow)', DS, 1.0)
# (2) NQ futures
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth & ~n.roll]; n['dt'] = pd.to_datetime(n.dt)
sym_day = n.groupby('day').sym.agg(lambda s: s.iloc[-1]); nb = n.set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
nqy = yint('NQ=F', '5m'); nb = pd.concat([nb, nqy[nqy.index > nb.index.max()]])
PN = points(nb, 5); sd = pd.Series(sym_day.values, index=pd.to_datetime(sym_day.index)).reindex(PN.index)
for nm, FF in (('NQ futures (S&P flow)', SPX), ('NQ futures (NDX flow)', NDX)):
    DN = frame(PN, FF.copy())
    if nm.startswith('NQ futures (NDX'):                      # NDX flow uses NQ's own r (already, since frame uses PN)
        pass
    same = (sd == sd.shift(1)) | sd.isna(); DN = DN[same.reindex(DN.index).fillna(True).values]
    if 'S&P' in nm:                                        # S&P flow must use the S&P's r, not NQ's: rebuild the flow from SPY's r on the same days
        for w, r in (('30', 'r1530'), ('60', 'r1500'), ('on', 'r1600')):
            rs = DS[r].reindex(DN.index); DN[f'flow{w}'] = DN.K * (1 + DN.Kp * rs) - DN.Kp * (1 + rs)
        DN = DN.dropna(subset=['flow30'])
    report(nm, DN, .75 / 20000 * 1e4 * 0 + 0.4, pts_mult=True)
# (3) large caps
rows = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk in ('SPY', 'QQQ'): continue
    b = lse15(tk); P = points(b, 15); D = frame(P, SPX).join(DS[['flow30', 'r1530']].rename(columns={'flow30': 'F', 'r1530': 'rspy'}), how='inner'); D['tk'] = tk; rows.append(D)
L = pd.concat(rows); L = L.dropna(subset=['F', 'y30'])
X = np.c_[L.F * 1e4, L.r1530 * 1e4, L.rspy * 1e4]; m = sm.OLS(L.y30.values, sm.add_constant(X)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(L.index)[0]})
print(f"\n== 54 large caps, 15:30 -> 16:00 on the S&P flow (pooled, own r and SPY r controlled, SE clustered by day): b {m.params[1]:+.4f}, t {m.tvalues[1]:+.2f} (n {len(L):,} stock-days)")
lo, hi = DS.flow30.quantile(.1), DS.flow30.quantile(.9); L['g'] = np.where(L.F <= lo, 'S&P funds selling (bottom 10%)', np.where(L.F >= hi, 'S&P funds buying (top 10%)', 'middle 80%'))
L['era'] = ERA(L.yr)
for g, x in L.groupby('g'): print(f"   {g:32s} stocks 15:30 -> 16:00 mean {x.y30.mean():+.2f} bp | by era " + ' '.join(f"{e} {y.y30.mean():+.1f}" for e, y in x.groupby('era')))
pd.to_pickle(dict(SPY=DS, L=L), '/home/claude/data833/r864.pkl')
