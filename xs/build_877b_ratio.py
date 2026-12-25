"""877b: daily options ratio from the ThetaData EOD chains (IDEOLOGY 877b)."""
import zipfile, io, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); import sys; sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
T = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/theta/theta_backup.zip'
z = zipfile.ZipFile(T); files = sorted(x for x in z.namelist() if x.endswith('.parquet') and '_to_delete' not in x and '/DIA/' not in x)
V = {}
for f in files:
    tk = f.split('/')[1]
    try: d = pd.read_parquet(io.BytesIO(z.read(f)), columns=['created', 'volume', 'kind'])
    except Exception: continue
    d = d[d.kind == 'eod']
    if len(d): V.setdefault(tk, []).append(d.groupby(pd.to_datetime(d.created).dt.normalize()).volume.sum())
SH = {}
for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk in V: H = bars15(f); SH[tk] = H.volume.groupby(H.index.normalize()).sum()
rows = []
for tk, parts in V.items():
    if tk not in SH: continue
    c = pd.concat(parts).groupby(level=0).sum(); s = SH[tk]; r = (c * 100 / s.reindex(c.index)).replace([np.inf, -np.inf], np.nan).dropna()
    rows.append(pd.DataFrame({'tk': tk, 'date': r.index, 'r': r.values, 'med20': r.rolling(20, min_periods=10).median().values}))
R = pd.concat(rows); R.to_pickle('/home/claude/data867/ratio877.pkl'); print(R.tk.nunique(), 'names', R.date.min().date(), R.date.max().date(), len(R))
C = pd.read_pickle('/home/claude/data833/c851.pkl'); C['d0'] = C.entry.dt.normalize().astype('datetime64[ns]'); R['date'] = R.date.astype('datetime64[ns]')
m = pd.merge_asof(C.sort_values('d0'), R.sort_values('date').rename(columns={'date': 'rd'}), left_on='d0', right_on='rd', by='tk', allow_exact_matches=False)
print('Spearman (rebuilt 20d median vs book RATIO):', round(m[['med20', 'RATIO']].corr('spearman').iloc[0, 1], 2), '| covered trades', f"{m.med20.notna().mean():.0%}")
