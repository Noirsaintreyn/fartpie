"""Report 678 (declared in IDEOLOGY.md 678): overnight inventory on stock vector flips. Daily primary (677 flips), 1h secondary with premarket."""
import sys, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
def cl_diff(z, g, ycol='R', cl='mon'):
    ok = g.notna(); z, g = z[ok], g[ok]
    if (g == 1).sum() < 10 or (g == 0).sum() < 10: return np.nan, np.nan, int((g == 1).sum()), int((g == 0).sum())
    m = sm.OLS(z[ycol].values, sm.add_constant(g.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z[cl])[0]})
    return m.params[1], m.tvalues[1], int((g == 1).sum()), int((g == 0).sum())
def terc(Z, col, cut_from):
    c = cut_from[col].quantile([1 / 3, 2 / 3]).values
    return pd.Series(np.where(Z[col] <= c[0], 1.0, np.where(Z[col] >= c[1], 0.0, np.nan)), index=Z.index), c   # 1 = bottom third (short inventory), 0 = top third

# ================================================================ PRIMARY: daily
RAW = pd.read_pickle(SP + 'daily660.pkl')
for k, q in RAW.items(): q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
D = pd.read_pickle(SP + 'e677d.pkl'); g_, s_ = {}, {}
for tk, z in D.groupby('tk'):
    q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close'])
    tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs())); atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    on = np.log(q.open / q.close.shift()); idr = np.log(q.close / q.open); atrp = atr / q.close
    gap = (q.open - q.close.shift()) / atr.shift(); onsh = (on.rolling(10).sum() - idr.rolling(10).sum()) / atrp
    for k, t in z.t.items(): g_[k] = gap.get(t, np.nan); s_[k] = onsh.get(t, np.nan)
D['GAP'] = pd.Series(g_); D['ONSH'] = pd.Series(s_)
print(f"DAILY: {len(D)} flips; flip-day GAP in ATR: median {D.GAP.median():+.2f}, 10/90% {D.GAP.quantile(.1):+.2f} / {D.GAP.quantile(.9):+.2f}")
for setn, Z in (('ALL', D), ('HV', D[D.hv])):
    tr_ = Z[Z.split == 'train']
    for col, lab in (('GAP', 'gap DOWN (short inventory) minus gap UP (long)'), ('ONSH', 'overnight-light minus overnight-heavy (10d)')):
        g, c = terc(Z, col, tr_)
        a = cl_diff(Z[Z.split == 'train'], g[Z.split == 'train']); b = cl_diff(Z[Z.split == 'test'], g[Z.split == 'test'])
        er = [cl_diff(Z[f(Z.y)], g[f(Z.y)])[0] for _, f in ERAS]; same = sum(np.sign(e) == np.sign(b[0]) for e in er if e == e)
        ok = a[0] == a[0] and np.sign(a[0]) == np.sign(b[0]) and abs(b[1]) >= 3 and same >= 3
        lo, hi = Z[g == 1], Z[g == 0]
        print(f"  {setn} {col} ({lab}; cuts {c[0]:+.2f}/{c[1]:+.2f}): train {a[0]:+.2f} [t {a[1]:+.1f}] | test {b[0]:+.2f} [t {b[1]:+.1f}] n {b[2]}/{b[3]} | eras " + ' '.join(f'{e:+.2f}' for e in er) +
              f" | bottom third mean R {lo.R.mean():+.2f} win {np.mean(lo.net > 0):.0%} vs top {hi.R.mean():+.2f} win {np.mean(hi.net > 0):.0%} | PASS={ok}")
    mid = Z[(Z.GAP > Z.GAP.quantile(1 / 3)) & (Z.GAP < Z.GAP.quantile(2 / 3))]
    print(f"    {setn} GAP thirds mean R: bottom {Z[Z.GAP <= Z.GAP.quantile(1 / 3)].R.mean():+.2f} | middle {mid.R.mean():+.2f} | top {Z[Z.GAP >= Z.GAP.quantile(2 / 3)].R.mean():+.2f}")

# ================================================================ SECONDARY: 1h flips with premarket inventory
E673 = pd.read_pickle(SP + 'e673.pkl'); names = sorted(E673.tk.unique())
Y = yf.download(names, period='730d', interval='1h', prepost=True, group_by='ticker', progress=False, auto_adjust=False, threads=True); rows = []
for tk in names:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None)
    except Exception: continue
    m = q.index.hour * 60 + q.index.minute; rth = q[(m >= 570) & (m < 960)]; pre = q[(m >= 240) & (m < 570)]
    if len(rth) < 600 or tk not in RAW: continue
    d = RAW[tk].dropna(subset=['close']); tr = np.maximum(d.high - d.low, np.maximum((d.high - d.close.shift()).abs(), (d.low - d.close.shift()).abs())); datr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    day_open = rth.groupby(rth.index.normalize()).open.first(); day_close = rth.groupby(rth.index.normalize()).close.last(); prev_close = day_close.shift()
    ph = pre.groupby(pre.index.normalize()).high.max(); pl = pre.groupby(pre.index.normalize()).low.min()
    a_prev = datr.reindex(day_open.index - pd.Timedelta('1D'), method='ffill').values
    GAP = pd.Series((day_open.values - prev_close.values) / a_prev, index=day_open.index)
    POS = ((day_open - pl.reindex(day_open.index)) / (ph.reindex(day_open.index) - pl.reindex(day_open.index))).clip(0, 1)
    reg, lv, atr, _ = run_state_machine(rth[['open', 'high', 'low', 'close']].assign(datetime=rth.index)); reg, atr = np.asarray(reg), np.asarray(atr); c = rth.close.values; ix = rth.index
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 150: continue
        x = next((j for j in range(i + 1, len(rth)) if reg[j] != 1), None)
        if x is None: continue
        net = c[x] / c[i] - 1 - 0.0006; dd = ix[i].normalize()
        rows.append(dict(tk=tk, t=ix[i], day=dd, R=float(np.clip(net / (atr[i] / c[i]), -30, 60)), net=net, GAP=GAP.get(dd, np.nan), POS=POS.get(dd, np.nan), AM=ix[i].hour * 60 + ix[i].minute in (570, 630)))
H = pd.DataFrame(rows); H['y'] = H.t.dt.year
print(f"\n1H: {len(H)} flips on {H.tk.nunique()} names ({H.t.min():%Y-%m-%d} -> {H.t.max():%Y-%m-%d}); POS known for {H.POS.notna().mean():.0%}")
for setn, Z in (('all flips', H), ('morning flips (09:30 / 10:30 bars)', H[H.AM])):
    for col, lab in (('GAP', 'gap down minus gap up'), ('POS', 'open near premarket LOW minus near premarket HIGH')):
        g, c = terc(Z, col, Z); a = cl_diff(Z, g, cl='day'); yrs = [cl_diff(Z[Z.y == y], g[Z.y == y], cl='day')[0] for y in sorted(Z.y.unique())]
        print(f"  {setn} {col} ({lab}; cuts {c[0]:+.2f}/{c[1]:+.2f}): {a[0]:+.2f} [t {a[1]:+.1f}] n {a[2]}/{a[3]} | by year " + ' '.join(f'{y}:{v:+.2f}' for y, v in zip(sorted(Z.y.unique()), yrs)) +
              f" | short-inv mean R {Z[g == 1].R.mean():+.2f} win {np.mean(Z[g == 1].net > 0):.0%} vs long-inv {Z[g == 0].R.mean():+.2f} win {np.mean(Z[g == 0].net > 0):.0%}")
D.to_pickle(SP + 'e678d.pkl'); H.to_pickle(SP + 'e678h.pkl')
