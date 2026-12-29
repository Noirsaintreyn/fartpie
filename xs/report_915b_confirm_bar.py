"""915b (declared in IDEOLOGY before results): the confirmation bar after a 15m flip. Run from the repo root after 915."""
import glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'
X = pd.read_pickle('/home/claude/data912/out/flips915.pkl'); X = X[X.W1.notna()].copy()
for c in ('CONF', 'UNDER', 'NEV2', 'PNL2'): X[c] = np.nan
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)]
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = X.index[X.tk == tk]
    if not len(idx): continue
    b = rth(pd.read_parquet(f)); T = b.index.values; H, L, Cc = b.high.values, b.low.values, b.close.values
    for j in idx:
        i0 = np.searchsorted(T, np.datetime64(X.at[j, 't'])); ie = max(np.searchsorted(T, np.datetime64(X.at[j, 'exit']), 'right') - 1, i0)
        if i0 + 1 >= len(T) or ie <= i0 + 1: continue
        a = X.at[j, 'ATRP'] * Cc[i0]; e2 = Cc[i0 + 1]; X.at[j, 'CONF'] = (e2 - Cc[i0]) / a; X.at[j, 'UNDER'] = float(L[i0 + 1] < L[i0])
        hh = H[i0 + 2:ie + 1]; X.at[j, 'NEV2'] = float(len(hh) == 0 or hh.max() < e2 + .5 * a)
        xb = min(ie + 1, len(T) - 1); X.at[j, 'PNL2'] = Cc[ie] / e2 - 1
Z = X.dropna(subset=['CONF', 'TAKE']).copy(); Z['m'] = Z.t.dt.to_period('M')
lo, hi = {}, {}
for mm in sorted(Z.m.unique()):
    w = Z[(Z.m < mm) & (Z.m >= mm - 12)].CONF
    if len(w) >= 500: lo[mm], hi[mm] = w.quantile(1 / 3), w.quantile(2 / 3)
l, h = Z.m.map(lo).astype(float), Z.m.map(hi).astype(float); Z['CT'] = np.where(l.isna(), np.nan, np.where(Z.CONF <= l, 0, np.where(Z.CONF >= h, 2, 1)))
Z['HOLD'] = ((Z.CONF > 0) & (Z.UNDER == 0)).astype(float); Z['TOP'] = Z.groupby('m').TAKE.rank(pct=True) >= .8
print(f"flips still open after the confirmation bar: {len(Z)}; E2 base WORKS {Z.W2.mean():.1%} NEVER {Z.NEV2.mean():.1%}; HOLD share {Z.HOLD.mean():.0%}, UNDER share {Z.UNDER.mean():.0%}")
ok = []
for per in ('2019-21', '2022+'):
    g = Z[Z.per == per]; b2, n2 = g.W2.mean(), g.NEV2.mean(); print(f"\n{per}: base WORKS {b2:.1%} NEVER {n2:.1%} pnl {g.PNL2.mean():+.2%} (n {len(g)})")
    for nm, s in (('CONF top third', g.CT == 2), ('CONF bottom third', g.CT == 0), ('HOLD (closed up, no undercut)', g.HOLD == 1), ('UNDER (took the flip low)', g.UNDER == 1),
                  ('TAKE top fifth', g.TOP), ('TAKE top fifth + HOLD', g.TOP & (g.HOLD == 1)), ('CHECK>=3', g.CHECK >= 3), ('CHECK>=3 + HOLD', (g.CHECK >= 3) & (g.HOLD == 1))):
        x = g[s]; d = x.W2.mean() - b2; print(f"  {nm:32s} n {len(x):5d} WORKS {x.W2.mean():.1%} ({d:+.1%}) NEVER {x.NEV2.mean():.1%} ({x.NEV2.mean() - n2:+.1%}) pnl {x.PNL2.mean():+.2%}")
        ok.append((nm, per, d >= .05 and x.NEV2.mean() < n2))
print('\nPASS (both periods): ' + ', '.join(n for n in dict.fromkeys(k for k, _, _ in ok) if all(v for k, p, v in ok if k == n)) or 'none')
