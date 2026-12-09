"""Report 680 (declared in IDEOLOGY.md 680): a bottom half for large-cap 15m / 1h bull flips from earlier bad-side tags (GAPDN, R5UP, LATER, ABOVE 1h SMA100).
T1 15m 4 names 2018-2026 split | T2 1h 54 option names Dec 2024-Dec 2026 | T3 15m 54 names Sep-Dec 2026 (unseen window)."""
import sys, glob, os, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
MAIN = '/home/claude/wt_main/live_data/'; SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
NAMES = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{MAIN}opt_feat_seed/*.csv'))

def flips(q, tf, cost=0.0003, min_i=150):
    """q: RTH bars, ET-naive bar-start index. -> completed bull flips with R and the declared bad-side tags."""
    q = q[~q.index.duplicated()].sort_index(); o, h, l, c = (q[k].values for k in ('open', 'high', 'low', 'close'))
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr); n = len(c)
    day = q.index.normalize(); dc = q.close.groupby(day).last(); do = q.open.groupby(day).first()
    prevc = dc.shift(1); r5 = dc.shift(1) / dc.shift(6) - 1
    step = pd.Timedelta('15min') if tf == '15m' else pd.Timedelta('1h'); end = pd.Series(np.minimum((q.index + step).values, (day + pd.Timedelta('16h')).values), index=q.index)
    if tf == '15m':
        h1 = q.close.resample('60min', origin='start_day', offset='9h30min').last().dropna()
        h1e = pd.Series(np.minimum((h1.index + pd.Timedelta('1h')).values, (h1.index.normalize() + pd.Timedelta('16h')).values), index=h1.index)
        sma = pd.DataFrame({'known': h1e.values, 'sma': h1.rolling(100).mean().values}).dropna().sort_values('known')
        mm = pd.merge_asof(pd.DataFrame({'e': end.values}), sma, left_on='e', right_on='known', direction='backward'); SMA = mm.sma.values
    allf = np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1; seen = {}; rows = []
    for i in allf:
        d = day[i]; k = seen.get(d, 0); seen[d] = k + 1
        if i < min_i or not atr[i] > 0: continue
        x = next((j for j in range(i + 1, n) if reg[j] != 1), None)
        if x is None: continue
        net = c[x] / c[i] - 1 - 2 * cost; atrp = atr[i] / c[i]
        g = do.get(d) / prevc.get(d) - 1 if prevc.get(d) == prevc.get(d) else np.nan
        rows.append(dict(t=q.index[i], day=d, R=float(np.clip(net / atrp, -30, 60)), net=net,
                         GAPDN=float(g < 0) if g == g else np.nan, R5UP=float(r5.get(d) > 0) if r5.get(d) == r5.get(d) else np.nan, LATER=float(k >= 1),
                         ABOVE=(float(c[i] > SMA[i]) if SMA[i] == SMA[i] else np.nan) if tf == '15m' else np.nan))
    return pd.DataFrame(rows)

# prior-close option context: own charm rank (CHMLO) and cross-sectional skew rank (XSKEWHI, >= 15 names that day)
def own_rank(s): return s.rolling(253, min_periods=61).apply(lambda a: (a[:-1][~np.isnan(a[:-1])] < a[-1]).mean() if a[-1] == a[-1] and np.isfinite(a[:-1]).sum() > 30 else np.nan, raw=True)
SEED = {tk: pd.read_csv(f'{MAIN}opt_feat_seed/{tk}.csv', parse_dates=['date']).set_index('date').sort_index() for tk in NAMES}
CH = {tk: own_rank(X['charm']).shift(1) for tk, X in SEED.items() if X['charm'].notna().sum() > 100}
SK = pd.DataFrame({tk: X['skew'] for tk, X in SEED.items() if X['skew'].notna().sum() > 100}).sort_index()
XS = SK.rank(axis=1, pct=True).where(SK.notna().sum(axis=1) >= 15).shift(1)
GX = {tk: X['gex'].shift(1) for tk, X in SEED.items() if X['gex'].notna().sum() > 100}
def add_opt(Z):
    Z['CHMLO'] = [float(CH[tk].asof(d) <= 1 / 3) if tk in CH and CH[tk].asof(d) == CH[tk].asof(d) else np.nan for tk, d in zip(Z.tk, Z.day)]
    Z['XSKEWHI'] = [float(XS[tk].asof(d) >= 2 / 3) if tk in XS and XS[tk].asof(d) == XS[tk].asof(d) else np.nan for tk, d in zip(Z.tk, Z.day)]
    Z['NEG'] = [float(GX[tk].asof(d) < 0) if tk in GX and GX[tk].asof(d) == GX[tk].asof(d) else np.nan for tk, d in zip(Z.tk, Z.day)]
    return Z

def cl(z, g):
    ok = g.notna(); z, g = z[ok], g[ok]
    if (g == 1).sum() < 8 or (g == 0).sum() < 8: return np.nan, np.nan
    m = sm.OLS(z.R.values, sm.add_constant(g.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.day)[0]}); return m.params[1], m.tvalues[1]
def score(Z, tf):
    F = ['GAPDN', 'R5UP', 'LATER'] + (['ABOVE'] if tf == '15m' else []); Z = Z.dropna(subset=F).copy(); Z['BAD'] = Z[F].sum(axis=1); Z['BOT'] = (Z.BAD >= 2).astype(float); return Z, F
def show(Z, F, lab, split=None):
    b, t = Z[Z.BOT == 1], Z[Z.BOT == 0]; d = cl(Z, Z.BOT)
    print(f"  {lab}: n {len(Z)} | BOTTOM (BAD>=2) {len(b)} ({len(b) / len(Z):.0%}) mean R {b.R.mean():+.2f} win {np.mean(b.net > 0):.0%} med net {b.net.median() * 1e4:+.0f}bp | TOP {t.R.mean():+.2f} win {np.mean(t.net > 0):.0%} | bottom-top {d[0]:+.2f} [t {d[1]:+.1f}]")
    print('     by BAD count: ' + ' | '.join(f"{k}: {Z[Z.BAD == k].R.mean():+.2f} (n {int((Z.BAD == k).sum())})" for k in sorted(Z.BAD.unique())))
    print('     single flags on-off: ' + ' | '.join(f"{f} {cl(Z, Z[f])[0]:+.2f} [t {cl(Z, Z[f])[1]:+.1f}] on {Z[f].mean():.0%}" for f in F + [x for x in ('CHMLO', 'XSKEWHI') if x in Z and Z[x].notna().sum() > 50]))
    if split == 'split':
        out = {}
        for nm, f in (('train 19-21', lambda y: (y >= 2019) & (y <= 2021)), ('test 18+22+', lambda y: (y <= 2018) | (y >= 2022))):
            s = Z[f(Z.y)]; r = cl(s, s.BOT); out[nm] = r
            print(f"     {nm}: bottom {s[s.BOT == 1].R.mean():+.2f} top {s[s.BOT == 0].R.mean():+.2f} diff {r[0]:+.2f} [t {r[1]:+.1f}] | " + ' '.join(f"{x} {cl(s, s[x])[0]:+.2f}" for x in F))
        print('     eras bottom-top: ' + ' '.join(f"{e} {cl(Z[f(Z.y)], Z[f(Z.y)].BOT)[0]:+.2f}" for e, f in ERAS)); return out
    if split == 'year': print('     by year bottom-top: ' + ' '.join(f"{y} {cl(Z[Z.y == y], Z[Z.y == y].BOT)[0]:+.2f} (bot {Z[(Z.y == y) & (Z.BOT == 1)].R.mean():+.2f} top {Z[(Z.y == y) & (Z.BOT == 0)].R.mean():+.2f})" for y in sorted(Z.y.unique())))
    return d
def yahoo(names, interval, period):
    Y = yf.download(names, period=period, interval=interval, prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True); out = {}
    for tk in names:
        try:
            q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
            q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; out[tk] = q[(m >= 570) & (m < 960)]
        except Exception: pass
    return out

# ================================================================ T1 15m, 4 names, 2018 -> Oct 2026
out = []
for tk in ('AAPL', 'AMD', 'MSFT', 'NVDA'):
    q = pd.read_parquet(f'{MAIN}qr_bars/{tk}_15m.parquet'); q.index = pd.to_datetime(q.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None); q = q.drop(columns='datetime')
    m = q.index.hour * 60 + q.index.minute; q = q[(m >= 570) & (m < 960) & (q.index.dayofweek < 5)]
    f = flips(q, '15m'); f['tk'] = tk; out.append(f)
T1, F = score(add_opt(pd.concat(out, ignore_index=True)), '15m'); T1['y'] = T1.t.dt.year
print(f"T1 15m AAPL/AMD/MSFT/NVDA: {len(T1)} flips {T1.t.min():%Y-%m} -> {T1.t.max():%Y-%m}, mean R {T1.R.mean():+.2f}")
r1 = show(T1, F, 'all', 'split'); show(T1[T1.NEG == 1], F, 'inside net gamma < 0', 'split')

# ================================================================ T2 1h, 54 names, Dec 2024 -> Dec 2026
B1 = yahoo(NAMES, '1h', '730d'); out = []
for tk, q in B1.items():
    if len(q) < 600: continue
    f = flips(q, '1h'); f['tk'] = tk; out.append(f)
T2, F2 = score(add_opt(pd.concat(out, ignore_index=True)), '1h'); T2['y'] = T2.t.dt.year
print(f"\nT2 1h, {T2.tk.nunique()} names: {len(T2)} flips {T2.t.min():%Y-%m-%d} -> {T2.t.max():%Y-%m-%d}, mean R {T2.R.mean():+.2f}")
r2 = show(T2, F2, 'all', 'year'); show(T2[T2.NEG == 1], F2, 'inside net gamma < 0 (to Sep/Oct 2026)', 'year')

# ================================================================ T3 15m, 54 names, Yahoo 60d (unseen window)
B15 = yahoo(NAMES, '15m', '60d'); out = []
for tk, q in B15.items():
    if len(q) < 900: continue
    f = flips(q, '15m'); f['tk'] = tk; out.append(f)
T3, F3 = score(add_opt(pd.concat(out, ignore_index=True)), '15m'); T3['y'] = T3.t.dt.year
print(f"\nT3 15m, {T3.tk.nunique()} names: {len(T3)} flips {T3.t.min():%Y-%m-%d} -> {T3.t.max():%Y-%m-%d}, mean R {T3.R.mean():+.2f}")
r3 = show(T3, F3, 'all'); mid = T3.t.min() + (T3.t.max() - T3.t.min()) / 2
print('     halves bottom-top: ' + ' '.join(f"{nm} {cl(s, s.BOT)[0]:+.2f} (bot {s[s.BOT == 1].R.mean():+.2f} top {s[s.BOT == 0].R.mean():+.2f})" for nm, s in (('H1', T3[T3.t < mid]), ('H2', T3[T3.t >= mid]))))
te, tr = r1['test 18+22+'], r1['train 19-21']
ok = te[0] < 0 and te[1] <= -2 and tr[0] < 0 and r2[0] < 0 and r3[0] < 0
print(f"\nPASS = {ok}  (T1 test {te[0]:+.2f} t {te[1]:+.1f}; train {tr[0]:+.2f}; T2 {r2[0]:+.2f}; T3 {r3[0]:+.2f})")
for nm, Z in (('e680a', T1), ('e680b', T2), ('e680c', T3)): Z.to_pickle(SP + nm + '.pkl')
