"""Report 624 (Dec 3 2026, Rey: 'ye' = test both literature-derived ideas). DECLARED BEFORE RESULTS.
A) Lou-Polk-Skouras 'tug of war': GAP = trailing 60-session mean of (overnight return - intraday return) = mean(open_t/close_t-1 - 1 - (close_t/open_t - 1)), from RTH 15m bars, known through the PRIOR session. Two versions: OWN (the stock's own gap) and MKT (SPY's gap). Universe: ALL wide_T flips (S&P members, ratio >= 1.5, vector flips 15m and 1h) with 15m cache bars (many more names than the 23 theta names). Test: top tercile vs bottom tercile of the trailing-252-session PIT rank of GAP (own), and SPY GAP > 0 vs < 0 (mkt); month-paired diff in bp by era 19-21 | 22 | 23-24 | 25-26. The paper reports that a smoothed overnight-intraday gap predicts later strategy performance but I did not retrieve the sign, so BOTH signs are screened and the sign is read, not declared. Mechanism: when returns are being earned overnight (institutional/positioning flow) vs intraday (day-trader flow) the momentum-type flip is paid differently. 4 looks x 2 TF.
B) Option skew at the published horizon: theta_feat2 skew (put IV - call IV), 23 stocks (ETFs excluded), PIT rank within each stock (own, 252d) AND cross-sectional tercile each date; features lagged ONE session (signal at close d-1, enter close d); forward close-to-close returns 1, 5, 21 sessions (from spot). Declared (Xing-Zhang-Zhao): steep skew (high) -> LOWER forward returns, strongest at 5-21 sessions, i.e. high-minus-low NEGATIVE. Our 622 flips result was POSITIVE (short-horizon, flips). Reading: month-clustered t of the date-averaged long-short (top-minus-bottom cross-sectional tercile) by era, and the own-rank version pooled. 3 horizons x 2 constructions.
No admission claims; screen counts printed."""
import sys, os, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
UP = '/mnt/user-data/uploads/fartpie/'; ET = 'America/New_York'; ERAS = ['19-21', '22', '23-24', '25-26']
def rth(df):
    df['dt'] = pd.to_datetime(df.datetime, utc=True).dt.tz_convert(ET).dt.tz_localize(None); m = df.dt.dt.hour * 60 + df.dt.dt.minute
    return df[(m >= 570) & (m < 960)].sort_values('dt').drop_duplicates('dt')
def daily(tk):
    f = glob.glob(UP + f'lse_ohlcv_cache/{tk}_15m_2018-01-01_*.parquet')
    if not f: return None
    H = rth(pd.read_parquet(f[0])); g = H.groupby(H.dt.dt.normalize()); d = pd.DataFrame({'o': g.open.first(), 'c': g.close.last()}); d['gap'] = (d.o / d.c.shift(1) - 1) - (d.c / d.o - 1); return d
def paired(a, b, min_n=40):
    if len(a) < min_n or len(b) < min_n: return np.nan, np.nan
    d = (a.groupby('mon').ret.mean() - b.groupby('mon').ret.mean()).dropna(); return ((d.mean() * 1e4, d.mean() / (d.std() / np.sqrt(len(d)))) if len(d) > 3 and d.std() > 0 else (np.nan, np.nan))
def line(lab, a, b):
    d, t = paired(a, b); s = f'{lab:44s} {len(a):5d}/{len(b):5d} {a.ret.mean()*1e4:+6.0f}/{b.ret.mean()*1e4:+6.0f} {d:+6.0f}({t:+4.1f}) |'
    for e in ERAS: de, te = paired(a[a.era == e], b[b.era == e], 25); s += f' {de:+5.0f}({te:+4.1f})' if not np.isnan(de) else '    --      '
    print(s)
# ---------- A
W = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); W = W[W.sp & (W.ratio >= 1.5)].copy(); W['entry'] = pd.to_datetime(W.entry); W['day'] = W.entry.dt.normalize(); W['mon'] = W.entry.dt.strftime('%Y-%m')
y = W.entry.dt.year; W['era'] = np.select([y <= 2021, y == 2022, y <= 2024], ERAS[:3], ERAS[3])
rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)
spy = daily('SPY'); mk = spy.gap.rolling(60).mean().shift(1)
F = {}; miss = 0
for tk in W.tk.unique():
    d = daily(tk)
    if d is None: miss += 1; continue
    g = d.gap.rolling(60).mean(); F[tk] = pd.DataFrame({'own': rk(g).shift(1), 'gap_raw': g.shift(1)})
FE = pd.concat(F, names=['tk', 'day']).reset_index(); W = W.merge(FE, on=['tk', 'day'], how='left'); W['mkt'] = mk.reindex(W.day).values
print(f'A) wide_T flips {len(W)}, tickers with bars {len(F)} (missing {miss}); with own gap rank {int(W.own.notna().sum())}; SPY gap median {np.nanmedian(mk)*1e4:+.1f}bp/day')
print(f'{"":44s} {"n a/b":>11s} {"mean a/b":>13s} {"diff(t)":>11s} | ' + ' '.join(f'{e:>11s}' for e in ERAS))
for tf, h in (('15m', False), ('1h', True)):
    D = W[W.h1 == h]; print(f'\n--- {tf}: {len(D)} flips base {D.ret.mean()*1e4:+.1f}bp')
    line('OWN gap rank top vs bottom tercile', D[D.own >= 2 / 3], D[D.own <= 1 / 3]); line('OWN gap > 0 (overnight>intraday) vs < 0', D[D.gap_raw > 0], D[D.gap_raw < 0])
    line('MKT (SPY) gap > 0 vs < 0', D[D.mkt > 0], D[D.mkt < 0]); q = D.mkt.rank(pct=True); line('MKT (SPY) gap top vs bottom tercile', D[q >= 2 / 3], D[q <= 1 / 3])
# ---------- B
TK = [f[:-4] for f in os.listdir(UP + 'data/theta_feat2') if f[:-4] not in ('QQQ', 'SPY', 'IWM', 'DIA')]; rows = []
for tk in TK:
    X = pd.read_csv(UP + f'data/theta_feat2/{tk}.csv', parse_dates=['date']).set_index('date').sort_index(); X = X[X['spot'].notna() & X['skew'].notna()]
    f = pd.DataFrame({'tk': tk, 'skew': X['skew'].shift(1), 'rk': rk(X['skew']).shift(1)}, index=X.index)
    for h in (1, 5, 21): f[f'r{h}'] = X['spot'].shift(-h) / X['spot'] - 1
    rows.append(f.reset_index().rename(columns={'date': 'day'}))
B = pd.concat(rows); B = B.dropna(subset=['skew']); B['mon'] = B.day.dt.strftime('%Y-%m'); yy = B.day.dt.year; B['era'] = np.select([yy <= 2021, yy == 2022, yy <= 2024], ERAS[:3], ERAS[3])
B['xsr'] = B.groupby('day')['skew'].rank(pct=True); B['n'] = B.groupby('day').tk.transform('count'); B = B[B.n >= 15]
print(f'\nB) skew horizon test: {len(B)} stock-days, {B.tk.nunique()} stocks, {B.day.min().date()}..{B.day.max().date()}')
print(f'{"":30s} {"horizon":>7s} {"hi-lo bp (t)":>16s} | ' + ' '.join(f'{e:>11s}' for e in ERAS))
for h in (1, 5, 21):
    c = f'r{h}'; D = B.dropna(subset=[c])
    for nm, hi, lo in (('cross-sectional tercile', D['xsr'] >= 2 / 3, D['xsr'] <= 1 / 3), ('own-rank tercile', D['rk'] >= 2 / 3, D['rk'] <= 1 / 3)):
        dd = (D[hi].groupby('day')[c].mean() - D[lo].groupby('day')[c].mean()).dropna(); m = dd.index.strftime('%Y-%m'); ee = np.select([dd.index.year <= 2021, dd.index.year == 2022, dd.index.year <= 2024], ERAS[:3], ERAS[3])
        mm = dd.groupby(m).mean(); s = f'{nm:30s} {h:>3d}d    {dd.mean()*1e4:+7.1f} ({mm.mean()/(mm.std()/np.sqrt(len(mm))):+4.1f}) |'
        for e in ERAS:
            x = dd[ee == e]; mx = x.groupby(x.index.strftime('%Y-%m')).mean(); s += f' {x.mean()*1e4:+5.1f}({mx.mean()/(mx.std()/np.sqrt(len(mx))) if len(mx)>3 and mx.std()>0 else np.nan:+4.1f})'
        print(s)
