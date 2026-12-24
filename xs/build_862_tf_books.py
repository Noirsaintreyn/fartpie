"""862: large-cap 15m / 30m / 45m / 1h vector-flip books built identically (IDEOLOGY 862)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; D6 = pd.read_pickle(S + 'daily660.pkl')
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
def bars(b15, minutes):
    b = EM.resample(b15, '15m', 'pre')
    if minutes == 15: return b
    if minutes == 60: return EM.resample(b15, '1h', 'pre')
    g = b.groupby([b.index.normalize(), pd.Grouper(freq=f'{minutes}min', origin='start_day', offset='9h30min')])
    r = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum')).dropna(subset=['close']); r.index = r.index.get_level_values(1); return r
ROWS = []
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6 or tk in ('SPY', 'QQQ'): continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; DF = EM.daily_feats(dn(D6[tk])); dfi = DF.index
    for mins, tf in ((15, '15m'), (30, '30m'), (45, '45m'), (60, '1h')):
        q = bars(b, mins)
        if len(q) < 200: continue
        reg, B, _ = EM._bar_feats(q); c, h = q.close.values.astype(float), q.high.values.astype(float); ia = B.IATR.values
        for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
            if i < 60: continue
            nx = np.where(reg[i + 1:] != 1)[0]
            if not len(nx): continue
            j = i + 1 + nx[0]; k = dfi.searchsorted(q.index[i].normalize(), 'left') - 1
            if k < 0: continue
            cf = np.where(c[i + 1:j + 1] >= c[i] + .5 * ia[i])[0]; c2 = c[j] / c[i + 1 + cf[0]] - 1 if len(cf) and i + 1 + cf[0] < j else np.nan
            ROWS.append(dict(tf=tf, tk=tk, t=q.index[i], exit=q.index[j], run=h[i + 1:j + 1].max() / c[i] - 1, pnl=c[j] / c[i] - 1, C2=c2, bars=j - i, **DF.iloc[k][EM.DFEAT].to_dict(), **B.iloc[i][EM.BFEAT].to_dict()))
A = pd.DataFrame(ROWS); A.to_pickle('/home/claude/data833/r862_books.pkl'); print(A.groupby('tf').size(), A.tk.nunique(), 'names')
