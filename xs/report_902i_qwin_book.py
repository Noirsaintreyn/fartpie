# 902 post-hoc: QWIN on the live book's own trades (C).
import sys, numpy as np, pandas as pd, warnings, glob; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_875_fullopt.py').read(); _p = src[:src.index("C['R0'] = C.RATIO;")]; _p = _p.replace(_p[_p.index('print("(1) per trade'):_p.index('def tpct')], ''); exec(_p)
from clean877 import flag_candidates
files = sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'))
C = C.reset_index(drop=True); C = C[~flag_candidates(C, files)].reset_index(drop=True)
P = pd.read_pickle('/home/claude/data902/daily.pkl'); LC = sorted(set(C.tk))
CL = pd.DataFrame({x: P[x].Close for x in LC if x in P}); days = CL.index
qe = sorted(set(days.to_series().groupby(days.to_period('Q')).max())); FIRST = {}
for q in qe:
    i = days.get_loc(q)
    if i < 70 or i + 5 >= len(days): continue
    q0 = days[days.to_period('Q') == q.to_period('Q')][0]; j0 = days.get_loc(q0) - 1; ref = i - 5
    qtd = CL.iloc[ref] / CL.iloc[j0] - 1; ok = qtd.notna(); w = qtd[ok] >= qtd[ok].quantile(.8)
    for d in days[i + 1: i + 6]: FIRST[d] = set(qtd[ok][w].index)
C['d0'] = C.entry.dt.normalize(); C['yr'] = C.entry.dt.year
C['QWIN'] = [tk in FIRST.get(d, set()) for d, tk in zip(C.d0, C.tk)]
C['h'] = np.where(C.yr.between(2019, 2021), 'train', 'test'); C['tf'] = np.where(C.h1, '1h', '15m')
print(f'book candidates {len(C):,}; QWIN {C.QWIN.sum()}  (winners = top fifth QTD of the book names at 6 sessions before quarter-end)')
for (h, tf), g in C.groupby(['h', 'tf']):
    on, off = g[g.QWIN].ret, g[~g.QWIN].ret
    print(f'{h:5s} {tf:3s} QWIN n {len(on):4d} {on.mean():+.2%} (win {(on > 0).mean():.0%}, median {on.median():+.2%}) vs rest {off.mean():+.2%} (win {(off > 0).mean():.0%}, median {off.median():+.2%})')
print('by year QWIN vs rest:', ' '.join(f"{y}:{g[g.QWIN].ret.mean():+.2%}({g.QWIN.sum()})v{g[~g.QWIN].ret.mean():+.2%}" for y, g in C.groupby('yr') if g.QWIN.any()))
print('by quarter-of-year:', C[C.QWIN].groupby(C.d0.dt.month).ret.agg(['count', 'mean']).round(4).to_dict('index'))
first = C[C.d0.isin(FIRST.keys())]
print('inside the first 5 sessions only: QWIN', f"{first[first.QWIN].ret.mean():+.2%}", 'other flips those days', f"{first[~first.QWIN].ret.mean():+.2%}", 'n', len(first))
pd.to_pickle(C[['tk', 'entry', 'exit', 'ret', 'h1', 'QWIN']], '/home/claude/data902/r902i.pkl')
