"""Report 675 (declared in IDEOLOGY.md 675): rank neg-gamma flips by IV/HAR, ATRP, HAR/ATRP. Daily primary (2018-2025), 1h secondary (2025)."""
import sys, json, glob, os, numpy as np, pandas as pd, warnings, statsmodels.api as sm, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; MAIN = '/home/claude/wt_main/'
HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']; C = 0.0004
GX = {os.path.basename(f)[:-4]: pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index() for f in glob.glob(MAIN + 'live_data/gex/*.csv')}
RAW = pd.read_pickle(SP + 'daily660.pkl')
ERAS = (('18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-25', lambda y: y >= 2024))
def daily_feats(q):
    q = q.copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    tr = np.maximum(q.high - q.low, np.maximum((q.high - q.close.shift()).abs(), (q.low - q.close.shift()).abs())); atrp = tr.ewm(alpha=1 / 14, adjust=False).mean() / q.close
    gk = (0.5 * np.log(q.high / q.low) ** 2 - (2 * np.log(2) - 1) * np.log(q.close / q.open) ** 2).clip(lower=1e-8)
    harf = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    return q, pd.DataFrame(dict(atrp=atrp, harf=harf), index=q.index)
def labels(tk, F, day):
    """prior-session values (point in time) for a flip whose signal bar is on `day`"""
    g = GX[tk]; g = g[g.index < day]; f = F[F.index < day]
    if not len(g) or not len(f) or (day - g.index[-1]).days > 5: return None
    iv = g.atm_iv.iat[-1]; harf, atrp = f.harf.iat[-1], f.atrp.iat[-1]
    return dict(NEG=float(g.net_gex.iat[-1] < 0), IVH=iv / (harf * np.sqrt(252)) if harf > 0 and iv == iv else np.nan, ATRP=atrp, XH=harf / atrp if atrp > 0 else np.nan)
rows = []
for tk in GX:
    if tk not in RAW: continue
    q, F = daily_feats(RAW[tk].dropna(subset=['open', 'high', 'low', 'close']))
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg = np.asarray(reg); cl = q.close.values; ix = q.index
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 260 or ix[i] < pd.Timestamp('2018-01-01') or ix[i] > pd.Timestamp('2025-12-30'): continue
        x = next((j for j in range(i + 1, len(q)) if reg[j] != 1), None)
        if x is None: continue
        L = labels(tk, F, ix[i] + pd.Timedelta('1D'))          # values known at the flip-day close (that day's GEX/IV row is end-of-day)
        if L is None: continue
        ret = cl[x] / cl[i] - 1 - 2 * C; rows.append(dict(tk=tk, t=ix[i], ret=ret, R=float(np.clip(ret / (atr[i] / cl[i]), -30, 60)), hold=x - i, **L))
D = pd.DataFrame(rows); D['mon'] = D.t.dt.to_period('M').astype(str); D['y'] = D.t.dt.year; D['split'] = np.where((D.y >= 2019) & (D.y <= 2021), 'train', 'test')
def cdiff(z, g, col):
    z = z[g.notna()]; gg = g[g.notna()]
    if (gg == 1).sum() < 8 or (gg == 0).sum() < 8: return np.nan, np.nan, int((gg == 1).sum()), int((gg == 0).sum())
    m = sm.OLS(z[col].values, sm.add_constant(gg.values.astype(float))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(z.mon)[0]})
    return m.params[1], m.tvalues[1], int((gg == 1).sum()), int((gg == 0).sum())
def rep(lab, Z, gcol, col='R'):
    out = []
    for part in ('train', 'test'):
        z = Z[Z.split == part]; out.append(cdiff(z, z[gcol], col))
    er = []
    for _, f in ERAS:
        z = Z[f(Z.y)]; er.append(cdiff(z, z[gcol], col)[0])
    same = sum(np.sign(e) == np.sign(out[1][0]) for e in er if e == e)
    ok = out[0][0] == out[0][0] and np.sign(out[0][0]) == np.sign(out[1][0]) and abs(out[1][1]) >= 2.5 and same >= 3
    print(f"  {lab:42s} train {out[0][0]:+.2f} [t {out[0][1]:+.1f}] n {out[0][2]}/{out[0][3]} | test {out[1][0]:+.2f} [t {out[1][1]:+.1f}] n {out[1][2]}/{out[1][3]} | eras " + ' '.join(f'{e:+.2f}' for e in er) + f" | PASS={ok}")
print(f'DAILY: {len(D)} bull flips on {D.tk.nunique()} names 2018-2025 (NEG {int(D.NEG.sum())}); mean R all {D.R.mean():+.2f}, mean % {D.ret.mean() * 100:+.2f}')
D['gNEG'] = D.NEG
print('=== reference: NEG (prior-day net GEX < 0) minus not NEG, all flips'); rep('NEG - not NEG, R', D, 'gNEG'); rep('NEG - not NEG, % return', D, 'gNEG', 'ret')
N = D[D.NEG == 1].copy(); tr = N[N.split == 'train']
print(f'=== within NEG flips (n {len(N)}): better tercile minus worse tercile (cuts from 2019-21 NEG flips)')
for var, hyp in (('IVH', -1), ('ATRP', 1), ('XH', 1)):
    c = (tr[var] * hyp).quantile([1 / 3, 2 / 3]).values; v = N[var] * hyp
    N[f'g{var}'] = np.where(v >= c[1], 1.0, np.where(v <= c[0], 0.0, np.nan))
    name = {'IVH': 'low IV/HAR (cheap options) - high', 'ATRP': 'high ATRP - low', 'XH': 'high HAR/ATRP (expansion) - low'}[var]
    rep(name + ', R', N, f'g{var}'); rep(name + ', % return', N, f'g{var}', 'ret')
    for k, lab_ in ((1.0, 'better third'), (0.0, 'worse third')):
        z = N[N[f'g{var}'] == k]; print(f'      {var} {lab_}: n {len(z)} win {np.mean(z.ret > 0):.0%} mean {z.ret.mean() * 100:+.2f}% median {z.ret.median() * 100:+.2f}% mean R {z.R.mean():+.2f}')
D.to_pickle(SP + 'e675d.pkl')

# ---------------- secondary: 1h flips Dec 2024 - Dec 2025, premarket + RTH bars
names = [t for t in GX if t != 'QQQ']
Y = yf.download(names, period='730d', interval='1h', prepost=True, group_by='ticker', progress=False, auto_adjust=False, threads=True); H = []
for tk in names:
    try:
        q = (Y[tk] if isinstance(Y.columns, pd.MultiIndex) else Y).dropna(subset=['Close']).rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]
        q.index = q.index.tz_convert('America/New_York').tz_localize(None); m = q.index.hour * 60 + q.index.minute; q = q[(m >= 240) & (m < 960)]
        if len(q) < 500 or tk not in RAW: continue
        _, F = daily_feats(RAW[tk].dropna(subset=['open', 'high', 'low', 'close']))
        reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg = np.asarray(reg); cl = q.close.values; ix = q.index
        for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
            if i < 150 or ix[i] > pd.Timestamp('2025-12-30') or not (570 <= ix[i].hour * 60 + ix[i].minute < 960): continue
            x = next((j for j in range(i + 1, len(q)) if reg[j] != 1), None)
            if x is None: continue
            L = labels(tk, F, ix[i].normalize())
            if L is None: continue
            ret = cl[x] / cl[i] - 1 - 2 * C; H.append(dict(tk=tk, t=ix[i], ret=ret, **L))
    except Exception as e: print('1h skip', tk, str(e)[:60])
H = pd.DataFrame(H)
print(f'\n1H (descriptive, {H.t.min():%Y-%m} -> {H.t.max():%Y-%m}): {len(H)} RTH bull flips on {H.tk.nunique()} names, NEG {int(H.NEG.sum())}; all mean {H.ret.mean() * 100:+.3f}% win {np.mean(H.ret > 0):.0%}')
print(f"  NEG {H[H.NEG == 1].ret.mean() * 100:+.3f}% (win {np.mean(H[H.NEG == 1].ret > 0):.0%}) vs not NEG {H[H.NEG == 0].ret.mean() * 100:+.3f}% (win {np.mean(H[H.NEG == 0].ret > 0):.0%})")
HN = H[H.NEG == 1]
for var, hyp in (('IVH', -1), ('ATRP', 1), ('XH', 1)):
    c = (D[(D.NEG == 1) & (D.split == 'train')][var] * hyp).quantile([1 / 3, 2 / 3]).values; v = HN[var] * hyp     # daily-train cuts (fixed before looking at 1h)
    b, w = HN[v >= c[1]], HN[v <= c[0]]
    print(f"  NEG 1h flips by {var}: better third n {len(b)} mean {b.ret.mean() * 100:+.3f}% win {np.mean(b.ret > 0):.0%} | worse third n {len(w)} mean {w.ret.mean() * 100:+.3f}% win {np.mean(w.ret > 0):.0%}")
H.to_pickle(SP + 'e675h.pkl')
