"""Report 906 T4-T6 (declared in IDEOLOGY before results): stock / index vector flips with 0DTE-only option reads.
T4 own 0DTE book (Friday flips; PCV0 = Friday 0DTE put/call volume -> Monday flips) vs all-expiry features on the same flips (live_data/opt_feat_seed, prior close).
T5 QQQ 0DTE state on every flip of the 23 names vs QQQ all-expiry. T6 entry below the 0DTE zero-gamma level vs above (QQQ / SPY 15m flips daily, 23 names on Fridays).
Run: python3 -I xs/report_906b_flips.py (from the repo root)"""
import pandas as pd, numpy as np, os, sys, glob, pickle
sys.path.insert(0, '/home/claude/fartpie/xs'); from vector_pine import run_state_machine
UP = '/mnt/user-data/uploads/fartpie/'; F0 = '/home/claude/data906/feat0/'; SEED = '/home/claude/wt_main/live_data/opt_feat_seed/'; ET = 'America/New_York'
N23 = ['AAPL', 'ADBE', 'AMD', 'AMZN', 'CAT', 'COST', 'CRM', 'DIS', 'GOOGL', 'HD', 'IBM', 'JPM', 'MCD', 'META', 'MSFT', 'NVDA', 'ORCL', 'SBUX', 'TGT', 'TSLA', 'UNH', 'UPS', 'WMT']
N23 = [t for t in N23 if os.path.exists(F0 + t + '.csv')]
W0 = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); W0 = W0[W0.sp & (W0.ratio >= 1.5)].copy(); W0['entry'] = pd.to_datetime(W0.entry); W0['day'] = W0.entry.dt.normalize()
def rk_obs(s, w):                     # rank of each value among the prior w observations of the same series (only observations that exist)
    s = s.dropna(); return s.rolling(w + 1, min_periods=20).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)
def own0(tk):
    Z = pd.read_csv(F0 + tk + '.csv', parse_dates=['date', 'nd']); B = Z.dropna(subset=['nd']).set_index('nd'); B.index = B.index.normalize()
    dts = list(pd.DatetimeIndex(Z.date)); nx = dict(zip(dts[:-1], dts[1:]))
    pcv = pd.Series({nx[d]: v for d, v, n in zip(Z.date, Z.pc_vol0, Z.vol0) if d in nx and np.isfinite(v) and n > 0}, dtype=float)
    F = pd.DataFrame(index=B.index.union(pcv.index)); F['gex0'] = B.gex0; F['zg0_rel'] = B.zg0_rel
    F['r_skew0'] = rk_obs(B.skew0, 52); F['r_charm0'] = rk_obs(B.charm0, 52); F['r_pcv0'] = rk_obs(pcv, 52); return F
def allx(tk):
    X = pd.read_csv(SEED + tk + '.csv', parse_dates=['date']).set_index('date').sort_index()
    rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)
    F = pd.DataFrame(index=X.index); F['gex'] = X.gex; F['r_skew'] = rk(X['skew']); F['r_charm'] = rk(X.charm); F['r_pcv'] = rk(X.pc_vol); return F.shift(1)
W = W0[W0.tk.isin(N23)].copy()
OWN = pd.concat({t: own0(t) for t in N23}, names=['tk', 'day']).reset_index(); ALL = pd.concat({t: allx(t) for t in N23}, names=['tk', 'day']).reset_index()
W = W.merge(OWN, on=['tk', 'day'], how='left').merge(ALL, on=['tk', 'day'], how='left')
y = W.entry.dt.year; W['mon'] = W.entry.dt.strftime('%Y-%m'); W['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test')
def era(t):
    y = t.dt.year; return np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ['18-19', '20-21', '22', '23-24'], '25-26')
W['era'] = era(W.entry)
def paired(a, b, col='ret', mon='mon'):
    d = (a.groupby(mon)[col].mean() - b.groupby(mon)[col].mean()).dropna()
    return (d.mean() * 1e4, d.mean() / (d.std() / np.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else np.nan)
RES = []
def show(D, A, B, lab, col='ret', tim='entry'):
    d, t = paired(D[A], D[B], col); out = []
    for h in ('train', 'test'):
        m = D.half == h; out.append(paired(D[A & m], D[B & m], col)[0])
    e0 = D[tim] >= '2022-11-01'; h1 = e0 & (D[tim] < '2024-07-01'); h2 = D[tim] >= '2024-07-01'
    dd = paired(D[A & e0], D[B & e0], col); x1 = paired(D[A & h1], D[B & h1], col)[0]; x2 = paired(D[A & h2], D[B & h2], col)[0]
    ok = t >= 2 and np.sign(out[0]) == np.sign(out[1]) == 1; ok2 = dd[1] >= 2 and np.sign(x1) == np.sign(x2) == 1
    eras = ' '.join(f"{e} {D[A & (D.era == e)][col].mean() * 1e4:+.0f}/{D[B & (D.era == e)][col].mean() * 1e4:+.0f}" for e in ['18-19', '20-21', '22', '23-24', '25-26'])
    print(f"  {lab:40s} n {int(A.sum()):5d}/{int(B.sum()):5d}  {D[A][col].mean() * 1e4:+6.1f} vs {D[B][col].mean() * 1e4:+6.1f}bp  diff {d:+6.1f} t {t:5.2f} | train {out[0]:+6.1f} test {out[1]:+6.1f} | 0DTE-era {dd[0]:+6.1f} t {dd[1]:.2f} halves {x1:+.0f}/{x2:+.0f}{'  PASS' if ok else ''}{'  PASS-0DTE-era' if ok2 else ''}")
    print(f"  {'':40s} eras A/B: {eras}"); RES.append((lab, d, t, ok, ok2)); return d, t
print('names', len(N23), N23, '| flips', len(W), '15m', int((~W.h1).sum()), '1h', int(W.h1.sum()))
print('\n=== T4 OWN 0DTE BOOK (Friday sessions; PCV0 on the session after a Friday) vs all-expiry on the SAME flips ===')
for h1 in (False, True):
    D = W[W.h1 == h1].reset_index(drop=True); tf = '1h' if h1 else '15m'
    print(f'\n -- {tf}: flips with own 0DTE book {int(D.gex0.notna().sum())}, with PCV0 {int(D.r_pcv0.notna().sum())} (of {len(D)}); base mean {D.ret.mean() * 1e4:+.1f}bp')
    for lab, c0, ca, kind in (('NEG gex<0 vs >=0', 'gex0', 'gex', 'neg'), ('SKW skew rank top vs bottom third', 'r_skew0', 'r_skew', 'rank'), ('CHM charm rank top vs bottom', 'r_charm0', 'r_charm', 'rank'), ('PCV put/call volume rank top vs bottom', 'r_pcv0', 'r_pcv', 'rank')):
        S = D[D[c0].notna() & D[ca].notna()].reset_index(drop=True)
        for src, c in (('0DTE', c0), ('all-expiry', ca)):
            A, B = ((S[c] < 0), (S[c] >= 0)) if kind == 'neg' else ((S[c] >= 2 / 3), (S[c] <= 1 / 3))
            show(S, A, B, f'{tf} {lab[:3]} [{src}]')
print('\n=== T5 QQQ 0DTE STATE on every flip of the 23 names vs QQQ all-expiry ===')
Z = pd.read_csv(F0 + 'QQQ.csv', parse_dates=['date', 'nd']); B = Z.dropna(subset=['nd']).set_index('nd'); B.index = B.index.normalize()
dts = list(pd.DatetimeIndex(Z.date)); nx = dict(zip(dts[:-1], dts[1:]))
pcvq = pd.Series({nx[d]: v for d, v, n in zip(Z.date, Z.pc_vol0, Z.vol0) if d in nx and np.isfinite(v) and n > 0}, dtype=float)
Q0 = pd.DataFrame({'q_gex0': B.gex0, 'q_rskew0': rk_obs(B.skew0, 252), 'q_rcharm0': rk_obs(B.charm0, 252)}).join(rk_obs(pcvq, 252).rename('q_rpcv0'), how='outer')
GA = pd.read_csv('/home/claude/wt_main/live_data/gex/QQQ.csv', parse_dates=['date']).set_index('date').sort_index(); GA.index = GA.index.normalize()
OG = pd.read_csv('/home/claude/fartpie/options_greeks_daily_QQQ.csv', parse_dates=['date']).set_index('date').sort_index(); OG.index = OG.index.normalize()
rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True)
QA = pd.DataFrame({'q_gex': GA.net_gex, 'q_rpcv': rk(GA.put_vol / GA.call_vol.clip(lower=1))}).join(rk(OG.skew_25d).rename('q_rskew'), how='outer').shift(1)
QA['q_rcharm'] = np.nan
def t5(Wx, tag):
    Wx = Wx.merge(Q0.rename_axis('day').reset_index(), on='day', how='left').merge(QA.rename_axis('day').reset_index(), on='day', how='left')
    for h1 in (False, True):
        D = Wx[Wx.h1 == h1].reset_index(drop=True); tf = '1h' if h1 else '15m'
        print(f'\n -- {tag} {tf}: flips with QQQ gex0 {int(D.q_gex0.notna().sum())} of {len(D)}')
        for lab, c0, ca, kind in (('NEG', 'q_gex0', 'q_gex', 'neg'), ('PCV', 'q_rpcv0', 'q_rpcv', 'rank'), ('SKW', 'q_rskew0', 'q_rskew', 'rank'), ('CHM', 'q_rcharm0', 'q_rcharm', 'rank')):
            S = D[D[c0].notna() & (D[ca].notna() if lab != 'CHM' else True)].reset_index(drop=True)
            for src, c in (('QQQ 0DTE', c0), ('QQQ all-expiry', ca)):
                if S[c].isna().all(): print(f'  {tf} {lab} [{src}] no all-expiry charm series on this machine'); continue
                A, Bm = ((S[c] < 0), (S[c] >= 0)) if kind == 'neg' else ((S[c] >= 2 / 3), (S[c] <= 1 / 3))
                show(S, A, Bm, f'{tf} {lab} [{src}]')
t5(W.copy(), '23 names')
W54 = W0.copy(); y = W54.entry.dt.year; W54['mon'] = W54.entry.dt.strftime('%Y-%m'); W54['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); W54['era'] = era(W54.entry)
print('\n (extra, NOT declared: the same QQQ reads on all 54 gated names)'); t5(W54, '54 names')
print('\n=== T6 ENTRY BELOW THE 0DTE ZERO-GAMMA LEVEL vs ABOVE (15m long flips, same-session exit, 4bp) ===')
files = {os.path.basename(f).split('_')[0]: f for f in glob.glob(UP + 'lse_ohlcv_cache/*_15m_2018-01-01_*.parquet')}
def rth(df):
    df['dt'] = pd.to_datetime(df['datetime'], utc=True).dt.tz_convert(ET).dt.tz_localize(None); m = df.dt.dt.hour * 60 + df.dt.dt.minute
    return df[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt').reset_index(drop=True)
def bars15(tk):
    if tk in files: return rth(pd.read_parquet(files[tk]))
    f = glob.glob(UP + f'lse_ohlcv_cache/{tk}_5m_2018-01-01_*.parquet')[0]; H = rth(pd.read_parquet(f)); H['g'] = H.dt.dt.floor('15min')
    return H.groupby('g').agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).reset_index().rename(columns={'g': 'dt'})
rows = []
for tk in ('QQQ', 'SPY'):
    H = bars15(tk); n = len(H); o_ = H.open.values; day = H.dt.dt.normalize().values; days = pd.DatetimeIndex(day); mm = (H.dt.dt.hour * 60 + H.dt.dt.minute).values
    pc = H.groupby(days).close.last().shift(1); Zt = pd.read_csv(F0 + tk + '.csv', parse_dates=['date', 'nd']); Bt = Zt.dropna(subset=['nd']).set_index('nd'); Bt.index = Bt.index.normalize()
    zr = Bt.zg0_rel.reindex(days).values; pcv = pc.reindex(days).values; gneg = (GA.net_gex.shift(1).reindex(days).values < 0) if tk == 'QQQ' else np.full(n, np.nan)
    regs, lv, a15, fls = run_state_machine(H[['high', 'low', 'close']])
    for i, dd in fls:
        if dd != 1: continue
        fb = i + 1; e = fb + 1
        if e + 1 >= n or not (585 <= mm[e] <= 870) or day[e] != day[fb - 1]: continue
        t0 = H.dt[e]
        if t0 < pd.Timestamp('2018-07-01') or t0 > pd.Timestamp('2026-09-30'): continue
        x = None
        for j in range(e + 1, n):
            if day[j] != day[e]: x = j - 1; break
            if regs[j - 1] == -1 or mm[j] >= 945: x = j; break
        if x is None: continue
        rows.append(dict(tk=tk, entry=t0, below0=(o_[e] / pcv[e] - 1 < zr[e]) if np.isfinite(zr[e]) and np.isfinite(pcv[e]) else np.nan, gneg=gneg[e], ret=o_[x] / o_[e] - 1 - 4e-4))
T6 = pd.DataFrame(rows); y = T6.entry.dt.year; T6['mon'] = T6.entry.dt.strftime('%Y-%m'); T6['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); T6['era'] = era(T6.entry)
for tk in ('QQQ', 'SPY', 'both'):
    D = (T6 if tk == 'both' else T6[T6.tk == tk]); D = D[D.below0.notna()].reset_index(drop=True); print(f'\n -- {tk} 15m long flips with a 0DTE zero-gamma level: {len(D)} (all flips {int((T6.tk == tk).sum()) if tk != "both" else len(T6)})')
    show(D, D.below0.astype(bool), ~D.below0.astype(bool), f'{tk} below 0DTE ZG vs above [0DTE]')
    S = D[D.gneg.notna()].reset_index(drop=True)
    if len(S): show(S, S.gneg.astype(bool), ~S.gneg.astype(bool), f'{tk} all-expiry net gamma<0 vs >=0 (same flips)')
# 23 names on Fridays: entry price from the 15m bars, prior close from the same bars (split-safe: zg0 is relative to theta's own spot)
R = []
for tk in N23:
    if tk not in files: continue
    H = bars15(tk); H['d'] = H.dt.dt.normalize(); pc = H.groupby('d').close.last().shift(1); op = H.set_index('dt').open
    D = W[(W.tk == tk) & (~W.h1) & W.zg0_rel.notna()].copy()
    if not len(D): continue
    D['eo'] = op.reindex(D.entry).values; D['pc'] = D.day.map(pc); D['below0'] = (D.eo / D.pc - 1) < D.zg0_rel; R.append(D[D.eo.notna() & D.pc.notna()])
R = pd.concat(R).reset_index(drop=True); print(f'\n -- 23 names, Friday 15m flips with a 0DTE zero-gamma level: {len(R)}')
show(R, R.below0, ~R.below0, '23 names below 0DTE ZG vs above [0DTE]')
S = R[R.gex.notna()].reset_index(drop=True); show(S, S.gex < 0, S.gex >= 0, '23 names all-expiry gex<0 vs >=0 (same flips)')
pickle.dump(dict(W=W, T6=T6, R=R, RES=RES), open('/home/claude/data906/out/r906b.pkl', 'wb'))
print('\nPASS:', [r[0] for r in RES if r[3]], '| PASS-0DTE-era:', [r[0] for r in RES if r[4]])
