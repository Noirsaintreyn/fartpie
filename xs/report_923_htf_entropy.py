"""923 (declared in IDEOLOGY before results): chop measures and higher-timeframe entropy on daily / 4h vector rejections. Run from the repo root after 920."""
import sys, glob, math, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore')
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']; AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
def shan(x, nb=10):
    x = x[np.isfinite(x)]; lo, hi = x.min(), x.max()
    if len(x) < 10 or hi <= lo: return np.nan
    c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / len(x); c = c[c > 0]; return -(c * np.log(c)).sum() / np.log(nb)
def perm(x, m=3):
    x = x[np.isfinite(x)]
    if len(x) < m + 10: return np.nan
    pats = {}
    for i in range(len(x) - m + 1): k = tuple(np.argsort(x[i:i + m])); pats[k] = pats.get(k, 0) + 1
    p = np.array(list(pats.values())) / sum(pats.values()); return -(p * np.log(p)).sum() / math.log(math.factorial(m))
E = pd.read_pickle('/home/claude/data918/out/events920.pkl'); E = E[E.kind == 'rej'].copy()
for c in ('ER20', 'ER60', 'CHOP14', 'ENT_D40', 'ENT_W20', 'PE_D40'): E[c] = np.nan
for tk in E.tk.unique():
    b = rth(pd.read_parquet(glob.glob(f'{LSE}{tk}_15m_*.parquet')[0])); D = b.groupby(b.index.normalize()).agg(AGG); W = D.resample('W-FRI').agg(AGG).dropna(subset=['close'])
    c = D.close.values; r = np.log(D.close).diff().values; wr = np.log(W.close).diff()
    pc = D.close.shift(1); tr = pd.concat([D.high - D.low, (D.high - pc).abs(), (D.low - pc).abs()], axis=1).max(axis=1)
    ci = 100 * np.log10(tr.rolling(14).sum() / (D.high.rolling(14).max() - D.low.rolling(14).min())) / np.log10(14)
    for ix in E.index[E.tk == tk]:
        d = E.at[ix, 't'].normalize(); i = D.index.searchsorted(d) - 1   # prior daily close
        if i < 70: continue
        ad = np.abs(np.diff(c[i - 60:i + 1]))
        E.at[ix, 'ER20'] = abs(c[i] - c[i - 20]) / ad[-20:].sum() if ad[-20:].sum() > 0 else np.nan; E.at[ix, 'ER60'] = abs(c[i] - c[i - 60]) / ad.sum() if ad.sum() > 0 else np.nan
        E.at[ix, 'CHOP14'] = ci.iloc[i]; E.at[ix, 'ENT_D40'] = shan(r[i - 39:i + 1]); E.at[ix, 'PE_D40'] = perm(r[i - 39:i + 1])
        w = wr[wr.index < d - pd.Timedelta(days=d.weekday())].values[-20:]; E.at[ix, 'ENT_W20'] = shan(w)
def tert(s, good_high):
    q = pd.qcut(s.rank(method='first'), 3, labels=False); return np.where(s.isna(), np.nan, np.where(q == (2 if good_high else 0), 1.0, np.where(q == (0 if good_high else 2), 0.0, np.nan)))
READS = [('ER20', True, 'efficiency ratio 20d (trending better)'), ('ER60', True, 'efficiency ratio 60d (trending better)'), ('CHOP14', False, 'choppiness index low (trending better)'),
         ('ENT_D40', False, 'daily-return entropy low'), ('ENT_W20', False, 'weekly-return entropy low'), ('PE_D40', False, 'daily permutation entropy low')]
print('READS on REJECTIONS (good third minus bad third): WIN pts [t] (train / test) | PEAK | RETURN | good-third WIN | inside QQQ bear good vs bad')
for tf in ('D', '4h'):
    R = E[E.tf == tf].copy(); print(f"  -- {tf} rejections n {len(R)}, base WIN {R.win.mean():.1%}")
    for c, gh, lab in READS:
        if tf == 'D' and c in ('ENT_D40', 'PE_D40'): lab += ' (same timeframe)'
        R['_x'] = tert(R[c], gh); Z = R.dropna(subset=['_x'])
        out = [sm.OLS(Z[y], sm.add_constant(Z._x)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.day)[0]}) for y in ('win', 'peak', 'ret')]
        d = lambda g: g[g._x == 1].win.mean() - g[g._x == 0].win.mean(); tr, te = d(Z[Z.half == 'train']), d(Z[Z.half == 'test']); ok = out[0].tvalues['_x'] >= 2 and tr > 0 and te > 0
        qb = Z[Z.QQQB == 0]
        print(f"  {lab:48s} WIN {out[0].params['_x'] * 100:+5.1f} [{out[0].tvalues['_x']:+5.2f}] ({tr * 100:+.1f} / {te * 100:+.1f}) | PEAK {out[1].params['_x']:+.2%} [{out[1].tvalues['_x']:+.2f}] | "
              f"RET {out[2].params['_x']:+.2%} [{out[2].tvalues['_x']:+.2f}] | good {Z[Z._x == 1].win.mean():.1%} | QQQ bear {qb[qb._x == 1].win.mean():.0%} vs {qb[qb._x == 0].win.mean():.0%} {'PASS' if ok else ''} | eras "
              + ' '.join(f"{e} {d(Z[Z.era == e]) * 100:+.0f}" for e in ERAS))
E.to_pickle('/home/claude/data918/out/events923.pkl')
