"""Report 677 (declared in IDEOLOGY.md 677): ICT-style concepts paired with vector bull flips. Daily primary (2017-2026, split), 1h secondary (2025-26)."""
import sys, json, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024))
K, W, R60 = 3, 10, 60
def swing_low_conf(l):
    """value of the most recent swing low confirmed by each bar (fractal, 3 bars each side, strict on the left)"""
    n = len(l); out = np.full(n, np.nan); cur = np.nan
    for t in range(n):
        j = t - K
        if j >= K and l[j] <= l[j - K:j + K + 1].min() and l[j] < l[j - K:j].min(): cur = l[j]
        out[t] = cur
    return out
def flips_with_feats(o, h, l, c, reg, atr, idx, cost, spy_l=None, htf=None, min_i=100):
    """-> list of dict per completed bull flip: R, net, and the concept flags."""
    n = len(c); sl = swing_low_conf(l); rows = []
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < max(min_i, R60 + 30) or not atr[i] > 0: continue
        x = next((j for j in range(i + 1, n) if reg[j] != 1), None)
        if x is None: continue
        atrp = atr[i] / c[i]; net = c[x] / c[i] - 1 - 2 * cost
        L = sl[i - W]; win = slice(i - W + 1, i + 1)
        sweep = bool(L == L and np.any((l[win] < L) & (c[win] > L)))
        disp = bool((c[i] - o[i]) / atr[i] >= 1.0 and (l[i] > h[i - 2] or l[i - 1] > h[i - 3]))
        disc = bool(c[i] < (h[i - R60 + 1:i + 1].max() + l[i - R60 + 1:i + 1].min()) / 2)
        smt = np.nan
        if spy_l is not None and np.isfinite(spy_l[i - 29:i + 1]).all():
            smt = float(l[i - 9:i + 1].min() < l[i - 29:i - 9].min() and spy_l[i - 9:i + 1].min() >= spy_l[i - 29:i - 9].min())
        leg_low = l[i - W + 1:i + 1].min(); lim = h[i] - 0.705 * (h[i] - leg_low); ote = np.nan
        for t in range(i + 1, x):
            if l[t] <= lim: fill = min(o[t], lim); ote = (c[x] / fill - 1 - 2 * cost) / atrp; break
        rows.append(dict(t=idx[i], R=float(np.clip(net / atrp, -30, 60)), net=net, SWEEP=float(sweep), DISP=float(disp), DISC=float(disc), SMT=smt,
                         HTF=float(htf[i] == 1) if htf is not None and htf[i] == htf[i] else np.nan, OTE=float(np.clip(ote, -30, 60)) if ote == ote else np.nan, atrp=atrp))
    return rows
def cl_diff(z, col, ycol='R', cl='mon'):
    g = z[col]; z = z[g.notna()]; g = g[g.notna()]
    if (g == 1).sum() < 10 or (g == 0).sum() < 10: return np.nan, np.nan, int((g == 1).sum()), int((g == 0).sum())
    m = sm.OLS(z[ycol].values, sm.add_constant(g.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z[cl])[0]})
    return m.params[1], m.tvalues[1], int((g == 1).sum()), int((g == 0).sum())
def add_mixes(D):
    D['SWEEP&DISP'] = D.SWEEP * D.DISP; D['SWEEP&DISC'] = D.SWEEP * D.DISC; D['DISP&HTF'] = D.DISP * D.HTF
    D['SWEEP&DISP&DISC'] = D.SWEEP * D.DISP * D.DISC; D['FULL(+HTF)'] = D.SWEEP * D.DISP * D.DISC * D.HTF
CON = ['SWEEP', 'DISP', 'DISC', 'HTF', 'SMT', 'SWEEP&DISP', 'SWEEP&DISC', 'DISP&HTF', 'SWEEP&DISP&DISC', 'FULL(+HTF)']

# ================================================================ PRIMARY: daily flips, daily660 panel
RAW = pd.read_pickle(SP + 'daily660.pkl')
for k, q in RAW.items(): q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
spy = RAW['SPY'].dropna(subset=['low']); rows = []
for tk, q in RAW.items():
    if tk in ('SPY', 'QQQ', 'IWM', 'RSP'): continue
    q = q.dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)]
    if len(q) < 400: continue
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr)
    wk = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna()
    wreg = pd.Series(np.asarray(run_state_machine(wk.assign(datetime=wk.index))[0]), index=wk.index)
    htf = wreg.reindex(q.index - pd.Timedelta('7D'), method='ffill').values                      # weekly regime of the last COMPLETED week (Friday at or before d-7... i.e. before this week)
    dv = (q.close * q.volume).rolling(20).median().values
    R_ = flips_with_feats(q.open.values, q.high.values, q.low.values, q.close.values, reg, atr, q.index, 0.0004, spy.low.reindex(q.index).values, htf, min_i=260)
    for r in R_:
        if r['t'] < pd.Timestamp('2017-06-01'): continue
        i = q.index.get_loc(r['t']); r.update(tk=tk, hv=bool(r['atrp'] >= 0.0665 and dv[i] >= 5e5)); rows.append(r)
D = pd.DataFrame(rows); D['mon'] = D.t.dt.to_period('M').astype(str); D['y'] = D.t.dt.year; D['split'] = np.where((D.y >= 2019) & (D.y <= 2021), 'train', 'test'); add_mixes(D)
D.to_pickle(SP + 'e677d.pkl')
print(f'DAILY: {len(D)} completed bull flips on {D.tk.nunique()} names ({D.t.min():%Y-%m} -> {D.t.max():%Y-%m}), HV {int(D.hv.sum())}; mean R {D.R.mean():+.2f}, win {np.mean(D.net > 0):.0%}')
for setn, Z in (('ALL', D), ('HV', D[D.hv])):
    print(f'\n=== DAILY {setn}: concept ON minus OFF, mean R (n on/off); share ON')
    for c in CON:
        tr = cl_diff(Z[Z.split == 'train'], c); te = cl_diff(Z[Z.split == 'test'], c)
        er = [cl_diff(Z[f(Z.y)], c)[0] for _, f in ERAS]; same = sum(np.sign(e) == np.sign(te[0]) for e in er if e == e)
        ok = tr[0] == tr[0] and te[0] == te[0] and np.sign(tr[0]) == np.sign(te[0]) and abs(te[1]) >= 3 and same >= 3
        on = Z[Z[c] == 1]
        print(f"  {c:16s} ON {Z[c].mean():4.0%} | train {tr[0]:+.2f} [t {tr[1]:+.1f}] n {tr[2]}/{tr[3]} | test {te[0]:+.2f} [t {te[1]:+.1f}] n {te[2]}/{te[3]} | eras " + ' '.join(f'{e:+.2f}' for e in er) +
              f" | ON win {np.mean(on.net > 0):.0%} mean R {on.R.mean():+.2f} median net {on.net.median() * 100:+.1f}% | PASS={ok}")
    f = Z[Z.OTE.notna()]
    print(f"  OTE limit entry: filled {len(f) / len(Z):.0%} of flips | filled flips: R from the limit {f.OTE.mean():+.2f} vs bought at the flip close {f.R.mean():+.2f} | per flip (unfilled = 0) {Z.OTE.fillna(0).mean():+.2f} vs {Z.R.mean():+.2f}"
          + ' | test: ' + f"{Z[Z.split == 'test'].OTE.fillna(0).mean():+.2f} vs {Z[Z.split == 'test'].R.mean():+.2f}" + ' | train: ' + f"{Z[Z.split == 'train'].OTE.fillna(0).mean():+.2f} vs {Z[Z.split == 'train'].R.mean():+.2f}")

# ================================================================ SECONDARY: 1h flips, 100 high-ATRP S&P names, Dec 2024 -> Dec 2026
E673 = pd.read_pickle(SP + 'e673.pkl'); names = sorted(E673.tk.unique())
Y = yf.download(names + ['SPY'], period='730d', interval='1h', prepost=False, group_by='ticker', progress=False, auto_adjust=False, threads=True)
def h1(t):
    q = (Y[t] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
    q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; return q[(m >= 570) & (m < 960)]
S1 = h1('SPY'); rows = []
for tk in names:
    try: q = h1(tk)
    except Exception: continue
    if len(q) < 600 or tk not in RAW: continue
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, atr = np.asarray(reg), np.asarray(atr)
    d = RAW[tk].dropna(subset=['close']); dreg = pd.Series(np.asarray(run_state_machine(d[['open', 'high', 'low', 'close']].assign(datetime=d.index))[0]), index=d.index)
    htf = dreg.reindex(q.index.normalize() - pd.Timedelta('1D'), method='ffill').values           # daily regime at the prior session's close
    R_ = flips_with_feats(q.open.values, q.high.values, q.low.values, q.close.values, reg, atr, q.index, 0.0003, S1.low.reindex(q.index).values, htf, min_i=150)
    for r in R_: r.update(tk=tk, KZ=float(r['t'].hour * 60 + r['t'].minute in (570, 630))); rows.append(r)
H = pd.DataFrame(rows); H['day'] = H.t.dt.normalize(); H['y'] = H.t.dt.year; add_mixes(H)
H.to_pickle(SP + 'e677h.pkl')
print(f'\n1H: {len(H)} completed bull flips on {H.tk.nunique()} names ({H.t.min():%Y-%m-%d} -> {H.t.max():%Y-%m-%d}); mean R {H.R.mean():+.2f}, win {np.mean(H.net > 0):.0%}')
for c in CON + ['KZ']:
    a = cl_diff(H, c, cl='day'); yrs = [cl_diff(H[H.y == y], c, cl='day')[0] for y in sorted(H.y.unique())]
    on = H[H[c] == 1]
    print(f"  {c:16s} ON {H[c].mean():4.0%} | all {a[0]:+.2f} [t {a[1]:+.1f}] n {a[2]}/{a[3]} | by year " + ' '.join(f'{y}:{v:+.2f}' for y, v in zip(sorted(H.y.unique()), yrs)) + f" | ON win {np.mean(on.net > 0):.0%} mean R {on.R.mean():+.2f}")
f = H[H.OTE.notna()]
print(f"  OTE limit entry: filled {len(f) / len(H):.0%} | filled: R from limit {f.OTE.mean():+.2f} vs flip close {f.R.mean():+.2f} | per flip (unfilled = 0) {H.OTE.fillna(0).mean():+.2f} vs {H.R.mean():+.2f}")
