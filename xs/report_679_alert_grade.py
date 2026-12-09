"""Report 679 (declared in IDEOLOGY.md 679): fixed-weight grade for signal-model alerts = SWEEP&DISP (677) + an option model with 458 lift. T1 15m 4 names 2018-2026 split, T2 1h 54 names Dec 2024 - Sep 2026."""
import sys, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
MAIN = '/home/claude/wt_main/live_data/'
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
K, W = 3, 10
def swing_low_conf(l):
    n = len(l); out = np.full(n, np.nan); cur = np.nan
    for t in range(n):
        j = t - K
        if j >= K and l[j] <= l[j - K:j + K + 1].min() and l[j] < l[j - K:j].min(): cur = l[j]
        out[t] = cur
    return out
def flips(q, cost=0.0003, min_i=150):
    """q: RTH bars (ET index). -> DataFrame of completed bull flips with R and SWEEP&DISP (677 definitions)."""
    o, h, l, c = (q[k].values for k in ('open', 'high', 'low', 'close'))
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr)
    sl = swing_low_conf(l); rows = []; n = len(c)
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < min_i or not atr[i] > 0: continue
        x = next((j for j in range(i + 1, n) if reg[j] != 1), None)
        if x is None: continue
        atrp = atr[i] / c[i]; net = c[x] / c[i] - 1 - 2 * cost
        L = sl[i - W]; win = slice(i - W + 1, i + 1)
        sweep = bool(L == L and np.any((l[win] < L) & (c[win] > L)))
        disp = bool((c[i] - o[i]) / atr[i] >= 1.0 and (l[i] > h[i - 2] or l[i - 1] > h[i - 3]))
        rows.append(dict(t=q.index[i], R=float(np.clip(net / atrp, -30, 60)), net=net, SD=float(sweep and disp), SW=float(sweep), DI=float(disp)))
    return pd.DataFrame(rows)
def feats(tk):
    """prior-close option features per date, ranks vs own trailing 252 rows (option_models.ranks), shifted one day."""
    X = pd.read_csv(f'{MAIN}opt_feat_seed/{tk}.csv', parse_dates=['date']).set_index('date').sort_index(); F = pd.DataFrame(index=X.index)
    rk = lambda s: s.rolling(253, min_periods=61).apply(lambda a: (a[:-1][~np.isnan(a[:-1])] < a[-1]).mean() if a[-1] == a[-1] and np.isfinite(a[:-1]).sum() > 30 else np.nan, raw=True)
    F['NEG'] = np.where(X.gex.notna(), (X.gex < 0).astype(float), np.nan)
    F['r_pc'] = rk(X['pc_vol']); F['r_sk'] = rk(X['skew']); F['r_ch'] = rk(X['charm'])
    m = X.pc_vol.rolling(253, min_periods=61); F['pcz'] = (X.pc_vol - X.pc_vol.shift(1).rolling(252, min_periods=60).mean()) / X.pc_vol.shift(1).rolling(252, min_periods=60).std()
    return F.shift(1)
def tag(Z, tf):
    Z['PCV'] = (Z.r_pc >= 2 / 3).astype(float).where(Z.r_pc.notna()); Z['PCZ'] = (Z.pcz > 1).astype(float).where(Z.pcz.notna())
    Z['SKW'] = (Z.r_sk >= 2 / 3).astype(float).where(Z.r_sk.notna()); Z['CHM'] = (Z.r_ch >= 2 / 3).astype(float).where(Z.r_ch.notna())
    lift = ['PCV', 'PCZ', 'SKW'] if tf == '15m' else ['CHM']
    Z['MODEL'] = Z[lift].fillna(0).max(axis=1); Z['ANY'] = Z[['NEG', 'PCV', 'PCZ', 'SKW', 'CHM'] if tf == '15m' else ['NEG', 'SKW', 'CHM']].fillna(0).max(axis=1)
    Z['PTS'] = Z.SD + Z.MODEL; Z['G'] = Z.PTS.map({2: 'A', 1: 'B', 0: 'C'}); return Z
def cl(z, g):
    ok = g.notna(); z, g = z[ok], g[ok]
    if (g == 1).sum() < 8 or (g == 0).sum() < 8: return np.nan, np.nan
    m = sm.OLS(z.R.values, sm.add_constant(g.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.day)[0]}); return m.params[1], m.tvalues[1]
def show(Z, lab, split=True):
    abc = pd.Series(np.where(Z.G == 'C', 0.0, 1.0), index=Z.index); ac = pd.Series(np.where(Z.G == 'A', 1.0, np.where(Z.G == 'C', 0.0, np.nan)), index=Z.index)
    print(f"  {lab}: n {len(Z)} | " + ' | '.join(f"{g} n {int((Z.G == g).sum())} ({(Z.G == g).mean():.0%}) mean R {Z[Z.G == g].R.mean():+.2f} win {np.mean(Z[Z.G == g].net > 0):.0%}" for g in 'ABC'))
    a = cl(Z, abc); b = cl(Z, ac); sd = cl(Z, Z.SD); md = cl(Z, Z.MODEL)
    print(f"     (A or B) - C {a[0]:+.2f} [t {a[1]:+.1f}] | A - C {b[0]:+.2f} [t {b[1]:+.1f}] | parts: SWEEP&DISP on-off {sd[0]:+.2f} [t {sd[1]:+.1f}] (on {Z.SD.mean():.0%}), lift model on-off {md[0]:+.2f} [t {md[1]:+.1f}] (on {Z.MODEL.mean():.0%})")
    if split:
        for nm, f in (('train 19-21', lambda y: (y >= 2019) & (y <= 2021)), ('test 18+22+', lambda y: (y <= 2018) | (y >= 2022))):
            s = Z[f(Z.y)]; print(f"     {nm}: (A or B) - C {cl(s, abc[s.index])[0]:+.2f} [t {cl(s, abc[s.index])[1]:+.1f}] | A - C {cl(s, ac[s.index])[0]:+.2f} | mean R A {s[s.G == 'A'].R.mean():+.2f} B {s[s.G == 'B'].R.mean():+.2f} C {s[s.G == 'C'].R.mean():+.2f}")
        print('     eras (A or B) - C: ' + ' '.join(f"{e} {cl(Z[f(Z.y)], abc[Z[f(Z.y)].index])[0]:+.2f}" for e, f in ERAS))
    else:
        print('     by year (A or B) - C: ' + ' '.join(f"{y} {cl(Z[Z.y == y], abc[Z[Z.y == y].index])[0]:+.2f} (A {Z[(Z.y == y) & (Z.G == 'A')].R.mean():+.2f} B {Z[(Z.y == y) & (Z.G == 'B')].R.mean():+.2f} C {Z[(Z.y == y) & (Z.G == 'C')].R.mean():+.2f})" for y in sorted(Z.y.unique())))
    return a

# ================================================================ T1: 15m, 4 names, 2018 -> Oct 2026
out = []
for tk in ('AAPL', 'AMD', 'MSFT', 'NVDA'):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None); q = q.drop(columns='datetime')
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]; q = q[~q.index.duplicated()].sort_index()
    f = flips(q); f['tk'] = tk; f['day'] = f.t.dt.normalize(); out.append(f.merge(feats(tk), left_on='day', right_index=True, how='left'))
T1 = tag(pd.concat(out, ignore_index=True), '15m'); T1['y'] = T1.t.dt.year; T1 = T1[T1.r_pc.notna()]
print(f"T1 15m: {len(T1)} flips with features, AAPL/AMD/MSFT/NVDA, {T1.t.min():%Y-%m} -> {T1.t.max():%Y-%m}; mean R {T1.R.mean():+.2f}")
r1 = show(T1, 'all 15m flips'); show(T1[T1.ANY == 1], 'channel subset (any model incl. NEG)')
s = T1[(T1.y <= 2018) | (T1.y >= 2022)]; abc = pd.Series(np.where(s.G == 'C', 0.0, 1.0), index=s.index); te = cl(s, abc)
t_ = T1[(T1.y >= 2019) & (T1.y <= 2021)]; tr = cl(t_, pd.Series(np.where(t_.G == 'C', 0.0, 1.0), index=t_.index))

# ================================================================ T2: 1h, 54 option-model names, Dec 2024 -> Sep 2026
import glob, os
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv'))
Y = yf.download(names, period='730d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True); out = []
for tk in names:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960)]
    except Exception: continue
    if len(q) < 600: continue
    f = flips(q); f['tk'] = tk; f['day'] = f.t.dt.normalize(); out.append(f.merge(feats(tk), left_on='day', right_index=True, how='left'))
T2 = tag(pd.concat(out, ignore_index=True), '1h'); T2['y'] = T2.t.dt.year; T2 = T2[T2.r_pc.notna() & (T2.t <= pd.Timestamp('2026-10-01'))]
print(f"\nT2 1h: {len(T2)} flips with features on {T2.tk.nunique()} names, {T2.t.min():%Y-%m-%d} -> {T2.t.max():%Y-%m-%d}; CHM known on {T2.r_ch.notna().mean():.0%}; mean R {T2.R.mean():+.2f}")
r2 = show(T2[T2.r_ch.notna()], 'all 1h flips (names with charm)', split=False); show(T2[T2.r_ch.notna() & (T2.ANY == 1)], 'channel subset', split=False)
ok = te[0] > 0 and te[1] >= 2 and tr[0] > 0 and r2[0] > 0
print(f"\nPASS = {ok}  (T1 test (A or B)-C {te[0]:+.2f} t {te[1]:+.1f}; train {tr[0]:+.2f}; T2 {r2[0]:+.2f})")
T1.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/e679a.pkl'); T2.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/e679b.pkl')
