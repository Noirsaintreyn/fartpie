"""Report 623 (Dec 3 2026, Rey: 'test all [the 622 leads] and maybe paired w multi time frame VWAP'). DECLARED BEFORE RESULTS.
(1) HOLDOUT of the 622 leads on a universe never used to find them: QQQ SPY IWM DIA long vector flips (15m and 1h, report 441/454 builder: RTH, entry bars 09:45-14:30 (15m) / 10:30-14:30 (1h), exit = opposite vector flip or the 15:45 / 15:30 open, 1bp cost; index ETFs ungated). Exit differs from wide_T (same-session vs multi-day), so this is a transfer test of the SIGNAL, not an exact replication. Leads (direction in brackets, from 622): L1 pc_vol high tercile beats low [15m +]; L2 term inverted worse than not [1h -]; L3 charm high beats low [1h +]; L4 gex HIGH tercile worse than low [15m -]; L5 tot_vol HOT (high tercile) AND term inverted worse than rest [15m -, 1h -] (the only 2025-26 'works now' flag). Features: prior-close, trailing-252d PIT ranks, theta_feat2. Read: sign agreement and month-clustered t on the ETFs, by era 18-21 | 22 | 23-24 | 25-26.
(2) MULTI-TIMEFRAME VWAP: VWAP anchored at the session open (D), the week's first session (W), and the month's first session (M), from 15m RTH bars, using bars strictly BEFORE the entry bar. Features: above_D, above_W, above_M (entry-bar open vs VWAP) and STACK = number of the three above (0-3). Hypothesis with mechanism: VWAP = average cost of everyone who traded in the window; a flip entered ABOVE all three means every horizon's average holder is in profit (no trapped overhead supply, buyers defending), so STACK=3 beats STACK<=1 [declared +]; the rival story (flip below VWAP = room to mean-revert up) is reported by sign, not hidden. Tested on wide_T flips (23 names, as 622) AND the ETF holdout.
(3) PAIRING: for each lead state x STACK state (3 vs <=1): cell mean vs all others, and the lead's lift inside each STACK state, on wide_T and ETFs.
Looks: ~5 leads x 2 universes + 4 VWAP features x 2 TF x 2 universes + pairing ~40; screen, counts printed. No admission claims."""
import sys, os, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
UP = '/mnt/user-data/uploads/fartpie/'; ET = 'America/New_York'; ERAS = ['18-21', '22', '23-24', '25-26']
def rth(df):
    df['dt'] = pd.to_datetime(df.datetime, utc=True).dt.tz_convert(ET).dt.tz_localize(None); m = df.dt.dt.hour * 60 + df.dt.dt.minute
    return df[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt').reset_index(drop=True)
def bars15(tk):
    f = glob.glob(UP + f'lse_ohlcv_cache/{tk}_15m_2018-01-01_*.parquet'); return rth(pd.read_parquet(f[0])) if f else None
def hourly(H):
    k = (H.dt - pd.Timedelta(minutes=30)).dt.floor('h') + pd.Timedelta(minutes=30)
    return H.groupby(k).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).rename_axis('dt').reset_index()
def vwap_feats(H, ts):
    """VWAP D/W/M from 15m bars H strictly before each ts; returns DataFrame vD,vW,vM,px"""
    tp = ((H.high + H.low + H.close) / 3).values; v = H.volume.values.astype(float); P = np.r_[0, np.cumsum(tp * v)]; V = np.r_[0, np.cumsum(v)]
    d = H.dt.dt.normalize(); keys = {'D': d, 'W': d - pd.to_timedelta(d.dt.dayofweek, unit='D'), 'M': d.dt.to_period('M').dt.to_timestamp()}
    start = {k: (np.arange(len(H)) - s.groupby(s).cumcount().values) for k, s in keys.items()}
    dts = H.dt.values; idx = np.searchsorted(dts, np.array(ts, dtype='datetime64[ns]'), side='left'); out = {k: np.full(len(ts), np.nan) for k in 'DWM'}; px = np.full(len(ts), np.nan)
    for j, i in enumerate(idx):
        if i < 2 or i >= len(H) or dts[i] != np.datetime64(ts[j]): continue
        px[j] = H.open.values[i]
        for k in 'DWM':
            if keys[k].iloc[i] != keys[k].iloc[i - 1]: continue
            s0 = start[k][i - 1]; vv = V[i] - V[s0]
            if vv > 0: out[k][j] = (P[i] - P[s0]) / vv
    return pd.DataFrame({'vD': out['D'], 'vW': out['W'], 'vM': out['M'], 'px': px})
def addv(T, tfmap):
    T = T.copy(); r = []
    for tk, g in T.groupby('tk'):
        H = tfmap.get(tk)
        if H is None: continue
        f = vwap_feats(H, g.entry.values); f.index = g.index; r.append(f)
    V = pd.concat(r) if r else pd.DataFrame(); T = T.join(V)
    for k in 'DWM': T['ab' + k] = np.where(T['v' + k].notna(), (T.px > T['v' + k]).astype(float), np.nan)
    T['stack'] = T[['abD', 'abW', 'abM']].sum(axis=1, min_count=3); return T
def prep(tk):
    X = pd.read_csv(UP + f'data/theta_feat2/{tk}.csv', parse_dates=['date']).set_index('date').sort_index()
    rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)
    F = pd.DataFrame(index=X.index)
    for c in ['gex', 'charm', 'pc_vol', 'tot_vol']: F['r_' + c] = rk(X[c])
    F['term'] = X.term; return F.shift(1)
def flags(T):
    T['PCV_hi'] = T.r_pc_vol >= 2 / 3; T['PCV_lo'] = T.r_pc_vol <= 1 / 3; T['CHM_hi'] = T.r_charm >= 2 / 3; T['CHM_lo'] = T.r_charm <= 1 / 3; T['GEX_hi'] = T.r_gex >= 2 / 3; T['GEX_lo'] = T.r_gex <= 1 / 3
    T['TINV'] = T.term < 0; T['HOT'] = (T.r_tot_vol >= 2 / 3) & (T.term < 0); T['S3'] = T['stack'] == 3; T['S01'] = T['stack'] <= 1; return T
def paired(a, b, min_n=25):
    if len(a) < min_n or len(b) < min_n: return np.nan, np.nan
    d = (a.groupby('mon').ret.mean() - b.groupby('mon').ret.mean()).dropna()
    return ((d.mean() * 1e4, d.mean() / (d.std() / np.sqrt(len(d)))) if len(d) > 3 and d.std() > 0 else (np.nan, np.nan))
def line(lab, a, b):
    d, t = paired(a, b); s = f'{lab:46s} {len(a):5d}/{len(b):5d} {a.ret.mean()*1e4:+6.0f}/{b.ret.mean()*1e4:+6.0f} {d:+6.0f}({t:+4.1f}) |'
    for e in ERAS: de, te = paired(a[a.era == e], b[b.era == e]); s += f' {de:+5.0f}({te:+4.1f})' if not np.isnan(de) else '    --      '
    print(s); return d, t
def suite(T, name):
    print(f'\n########## {name}: {len(T)} flips; stack coverage {T['stack'].notna().mean()*100:.0f}%')
    print(f'{"":46s} {"n a/b":>11s} {"mean a/b":>13s} {"diff(t)":>11s} | ' + ' '.join(f'{e:>11s}' for e in ERAS))
    for tf, h in (('15m', False), ('1h', True)):
        D = T[T.h1 == h]
        if len(D) < 100: continue
        print(f'\n--- {name} {tf}: {len(D)} flips, base {D.ret.mean()*1e4:+.1f}bp')
        print(' LEADS'); line('L1 pc_vol high vs low [15m +]', D[D.PCV_hi], D[D.PCV_lo]); line('L2 term inverted vs not [1h -]', D[D.TINV], D[~D.TINV & D.term.notna()]); line('L3 charm high vs low [1h +]', D[D.CHM_hi], D[D.CHM_lo]); line('L4 gex HIGH vs low [15m -]', D[D.GEX_hi], D[D.GEX_lo]); line('L5 tot_vol hot & term inverted vs rest [-]', D[D.HOT], D[~D.HOT])
        print(' VWAP'); 
        for k, lab in (('abD', 'above session VWAP vs below'), ('abW', 'above week VWAP vs below'), ('abM', 'above month VWAP vs below')): line(lab, D[D[k] == 1], D[D[k] == 0])
        line('STACK=3 vs STACK<=1', D[D.S3], D[D.S01]); line('STACK=3 vs rest', D[D.S3], D[~D.S3 & D['stack'].notna()])
        print(' PAIRED (lead state & stack state vs all others / lead lift inside stack)')
        for ln, m in (('PCV_hi', D.PCV_hi), ('TINV', D.TINV), ('CHM_hi', D.CHM_hi), ('GEX_hi', D.GEX_hi), ('HOT', D.HOT)):
            for sn, sm_ in (('S3', D.S3), ('S01', D.S01)):
                cell = m & sm_; line(f'{ln} & {sn} vs rest', D[cell], D[~cell & D['stack'].notna()]); line(f'  {ln} lift inside {sn}', D[cell], D[~m & sm_])
# ---- wide_T universe
W = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); TK = [f[:-4] for f in os.listdir(UP + 'data/theta_feat2')]
ETF = ['QQQ', 'SPY', 'IWM', 'DIA']; W = W[W.sp & (W.ratio >= 1.5) & W.tk.isin([t for t in TK if t not in ETF])].copy().reset_index(drop=True)
W['entry'] = pd.to_datetime(W.entry); W['day'] = W.entry.dt.normalize(); W['mon'] = W.entry.dt.strftime('%Y-%m'); y = W.entry.dt.year; W['era'] = np.select([y <= 2021, y == 2022, y <= 2024], ERAS[:3], ERAS[3])
FE = pd.concat({tk: prep(tk) for tk in TK}, names=['tk', 'day']).reset_index(); W = W.merge(FE, on=['tk', 'day'], how='left')
B15 = {tk: bars15(tk) for tk in W.tk.unique()}; W = flags(addv(W, B15)); suite(W, 'WIDE_T 23 names (as 622)')
# ---- ETF holdout (441/454 builder)
rows = []
for tk in ETF:
    H0 = bars15(tk)
    for tf, H, lo, hi, cut in (('15m', H0, 585, 870, 945), ('1h', hourly(H0), 630, 870, 930)):
        n = len(H); o_ = H.open.values; m_ = (H.dt.dt.hour * 60 + H.dt.dt.minute).values; day = H.dt.dt.normalize().values; regs, lv, a15, fls = run_state_machine(H[['high', 'low', 'close']])
        for i, dd in fls:
            if dd != 1: continue
            fb = i + 1; e = fb + 1
            if e + 1 >= n or not (lo <= m_[e] <= hi) or day[e] != day[fb - 1]: continue
            x = None
            for j in range(e + 1, n):
                if day[j] != day[e]: x = j - 1; break
                if regs[j - 1] == -dd or m_[j] >= cut: x = j; break
            if x is None: continue
            rows.append(dict(tk=tk, h1=(tf == '1h'), entry=H.dt[e], day=pd.Timestamp(day[e]), ret=o_[x] / o_[e] - 1 - 1e-4))
E = pd.DataFrame(rows); E['mon'] = E.entry.dt.strftime('%Y-%m'); y = E.entry.dt.year; E['era'] = np.select([y <= 2021, y == 2022, y <= 2024], ERAS[:3], ERAS[3]); E = E.merge(FE, on=['tk', 'day'], how='left')
E = flags(addv(E, {tk: bars15(tk) for tk in ETF})); print('\nETF long flips', E.groupby('h1').size().to_dict(), E.groupby('tk').size().to_dict()); suite(E, 'ETF HOLDOUT QQQ SPY IWM DIA (long flips, same-session exit)')
