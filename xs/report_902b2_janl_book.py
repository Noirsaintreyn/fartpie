# 902 T2 confirmation on the live book's own candidate trades (report_875 C, the population the live flip grade is fitted on).
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_875_fullopt.py').read(); _p = src[:src.index("C['R0'] = C.RATIO;")]; _p = _p.replace(_p[_p.index('print("(1) per trade'):_p.index('def tpct')], ''); exec(_p)
import glob
from clean877 import flag_candidates
files = sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'))
C = C.reset_index(drop=True); C = C[~flag_candidates(C, files)].reset_index(drop=True)
R = pd.read_pickle('/home/claude/data902/r902b.pkl'); LOS = R['LOS']
spy = pd.read_pickle('/home/claude/data902/daily.pkl')['SPY'].Close
J = set()
for y in range(2018, 2027): J |= set(spy.loc[f'{y}-01-01':].index[:10])
C['d0'] = C.entry.dt.normalize(); C['yr'] = C.entry.dt.year
C['JANL'] = [(d in J) and (tk in LOS.get(('lc', y), set())) for d, tk, y in zip(C.d0, C.tk, C.yr)]
print('columns', [c for c in C.columns][:25]); print(f'book candidates {len(C):,}, JANL {C.JANL.sum()}')
C['h'] = np.where(C.yr.between(2019, 2021), 'train', 'test')
tfc = 'tf' if 'tf' in C.columns else None
for keys, g in C.groupby(['h'] + ([tfc] if tfc else [])):
    on, off = g[g.JANL].ret, g[~g.JANL].ret
    print(keys, f'JANL n {len(on)} {on.mean():+.2%} (win {(on > 0).mean():.0%}) vs rest {off.mean():+.2%} (win {(off > 0).mean():.0%})')
print('by year JANL vs rest:', ' '.join(f"{y}:{g[g.JANL].ret.mean():+.2%}({g.JANL.sum()})v{g[~g.JANL].ret.mean():+.2%}" for y, g in C.groupby('yr') if g.JANL.any()))
Jn = C[C.d0.isin(J)]
print('inside January only: JANL', f"{Jn[Jn.JANL].ret.mean():+.2%}", 'other Jan flips', f"{Jn[~Jn.JANL].ret.mean():+.2%}")
