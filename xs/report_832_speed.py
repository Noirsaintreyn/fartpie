"""832 (info for Rey's options question): how fast do big-forecast flips run? Large caps 15m/1h, 828 M0 forecast."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True); C['P'] = pd.read_pickle('/home/claude/data808/r828.pkl')['M0 12m monthly'].values
for k in ('MFE', 'TPK', 'R1D', 'R3D', 'DUR'): C[k] = np.nan
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx): continue
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]; end = (H.index + pd.Timedelta(minutes=15)).values; hi, cl = H.high.values, H.close.values
    for i in idx:
        e, x = np.datetime64(C.at[i, 'entry']), np.datetime64(C.at[i, 'exit']); k = np.searchsorted(end, e, 'right') - 1; b = np.searchsorted(end, x, 'right')
        if k < 0 or b <= k + 1: continue
        seg = hi[k + 1:b] / cl[k] - 1; j = int(seg.argmax()); C.at[i, 'MFE'] = seg[j]; C.at[i, 'TPK'] = (j + 1) / 26; C.at[i, 'DUR'] = (b - k - 1) / 26
        C.at[i, 'R1D'] = seg[:26].max(); C.at[i, 'R3D'] = seg[:78].max()
Z = C.dropna(subset=['P', 'MFE']).copy(); Z['q'] = Z.groupby(Z.entry.dt.year).P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
print(f"{len(Z):,} large-cap 15m/1h flips with a forecast; time in trading days (26 x 15m bars = 1 day)")
for q, g in Z.groupby('q'):
    print(f"  fifth {q}: median run {g.MFE.median():.2%} | median days to the peak {g.TPK.median():.1f} (trade length {g.DUR.median():.1f}) | best move within 1 day {g.R1D.median():.2%}, within 3 days {g.R3D.median():.2%} | "
          f"reached +2% in 1 day {(g.R1D >= .02).mean():.0%}, in 3 days {(g.R3D >= .02).mean():.0%} | kept at the vector exit {g.ret.mean():+.2%}")
