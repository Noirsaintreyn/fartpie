"""Report 625 (Dec 3 2026, Rey 'yea'): cross-sectional skew (steepest put skew vs the other names the same day) as a skip/penalty on vector flips. DECLARED BEFORE RESULTS.
From 624: cross-sectional high-minus-low skew was NEGATIVE at 1/5/21d (published sign, Xing-Zhang-Zhao: steep skew = informed bad news), the within-stock rank POSITIVE (the 622 lead). Hypothesis (declared): flips on names whose skew is in the top cross-sectional tercile that day (prior close, 23 theta names, >=15 names present) underperform the bottom tercile: high-minus-low NEGATIVE, and SKIPPING the top tercile raises the mean per flip of the remaining flips. Flips = wide_T (S&P, ratio >= 1.5) 15m and 1h on the 23 names (as 622). Read: month-paired diff in bp by era 19-21 | 22 | 23-24 | 25-26, trades dropped by the skip, and the same inside the negative-gamma subset (the model) and with the own-rank skew shown beside it for the 622 contrast. 4 looks x 2 TF."""
import os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
UP = '/mnt/user-data/uploads/fartpie/'; ERAS = ['19-21', '22', '23-24', '25-26']
TK = [f[:-4] for f in os.listdir(UP + 'data/theta_feat2') if f[:-4] not in ('QQQ', 'SPY', 'IWM', 'DIA')]
rk = lambda s: s.rolling(252, min_periods=60).apply(lambda a: (a[:-1] < a[-1]).mean() if len(a) > 1 else np.nan, raw=True)
rows = []
for tk in TK:
    X = pd.read_csv(UP + f'data/theta_feat2/{tk}.csv', parse_dates=['date']).set_index('date').sort_index()
    rows.append(pd.DataFrame({'tk': tk, 'skew': X['skew'], 'own': rk(X['skew']), 'gex': X['gex']}, index=X.index).reset_index().rename(columns={'date': 'day'}))
S = pd.concat(rows); S['n'] = S.groupby('day').tk.transform('count'); S['xsr'] = S.groupby('day')['skew'].rank(pct=True); S = S[S.n >= 15].sort_values(['tk', 'day'])
for c in ('skew', 'own', 'xsr', 'gex'): S[c] = S.groupby('tk')[c].shift(1)                    # prior close known
W = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); W = W[W.sp & (W.ratio >= 1.5) & W.tk.isin(TK)].copy(); W['entry'] = pd.to_datetime(W.entry); W['day'] = W.entry.dt.normalize(); W['mon'] = W.entry.dt.strftime('%Y-%m')
y = W.entry.dt.year; W['era'] = np.select([y <= 2021, y == 2022, y <= 2024], ERAS[:3], ERAS[3]); W = W.merge(S[['tk', 'day', 'xsr', 'own', 'gex']], on=['tk', 'day'], how='left'); W = W[W.xsr.notna()]
def paired(a, b, min_n=40):
    if len(a) < min_n or len(b) < min_n: return np.nan, np.nan
    d = (a.groupby('mon').ret.mean() - b.groupby('mon').ret.mean()).dropna(); return ((d.mean() * 1e4, d.mean() / (d.std() / np.sqrt(len(d)))) if len(d) > 3 and d.std() > 0 else (np.nan, np.nan))
def line(lab, a, b):
    d, t = paired(a, b); s = f'{lab:46s} {len(a):5d}/{len(b):5d} {a.ret.mean()*1e4:+6.0f}/{b.ret.mean()*1e4:+6.0f} {d:+6.0f}({t:+4.1f}) |'
    for e in ERAS: de, te = paired(a[a.era == e], b[b.era == e], 25); s += f' {de:+5.0f}({te:+4.1f})' if not np.isnan(de) else '    --      '
    print(s)
print(f'flips with cross-sectional skew {len(W)}'); print(f'{"":46s} {"n a/b":>11s} {"mean a/b":>13s} {"diff(t)":>11s} | ' + ' '.join(f'{e:>11s}' for e in ERAS))
for tf, h in (('15m', False), ('1h', True)):
    D = W[W.h1 == h]; print(f'\n--- {tf}: {len(D)} flips base {D.ret.mean()*1e4:+.1f}bp')
    line('XS skew top vs bottom tercile', D[D.xsr >= 2 / 3], D[D.xsr <= 1 / 3]); line('XS skew top tercile vs rest', D[D.xsr >= 2 / 3], D[D.xsr < 2 / 3])
    line('OWN-rank skew top vs bottom tercile (622)', D[D.own >= 2 / 3], D[D.own <= 1 / 3])
    keep = D[D.xsr < 2 / 3]; line(f'SKIP top XS tercile: kept vs all ({len(D)-len(keep)} dropped)', keep, D)
    N = D[D.gex < 0]; print(f'  inside negative-gamma model (n {len(N)}):'); line('  XS skew top vs bottom tercile', N[N.xsr >= 2 / 3], N[N.xsr <= 1 / 3]); line('  SKIP top XS tercile: kept vs all', N[N.xsr < 2 / 3], N)
