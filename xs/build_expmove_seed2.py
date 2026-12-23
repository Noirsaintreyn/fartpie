"""Live seed ledger v2 (Dec 23 2026): large-cap flips WITH the 32-bar sequence, exits since Oct 2024 (the NN + BiLSTM trains on 24 months); sub-$5 rows kept from v1."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; D6 = pd.read_pickle(S + 'daily660.pkl')
def dnorm(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index)
    return z.sort_index()
rows = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; b = b[b.index >= '2023-06-01']
    DF = EM.daily_feats(dnorm(D6[tk]))
    for tf in ('15m', '1h'):
        r = EM.flips(EM.resample(b, tf, 'pre'), DF, seq=True)
        if len(r): rows.append(r.assign(book='lc', tf=tf, tk=tk))
LC = pd.concat(rows, ignore_index=True); LC = LC[LC.exit >= '2024-10-01']
old = pd.read_parquet('/home/claude/wt_main/live_data/expmove_seed.parquet'); SC = old[old.book == 'sc']
keep = ['book', 'tf', 'tk', 't', 'exit', 'px', 'run'] + EM.FEAT + EM.SCOLS
A = pd.concat([LC.reindex(columns=keep), SC.reindex(columns=keep)], ignore_index=True); A[EM.SCOLS] = A[EM.SCOLS].astype('float32')
A.to_parquet('/home/claude/wt_main/live_data/expmove_seed.parquet', index=False)
print(A.groupby(['book', 'tf']).size().to_dict(), 'LC seq NaN share', float(A.loc[A.book == 'lc', 'S0'].isna().mean()))
