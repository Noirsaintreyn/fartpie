"""857: post-flip bar features (first 1-3 bars after the flip) and remaining run / money from each bar's close (IDEOLOGY 857)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs')
import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
KEEP = set(map(tuple, pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't']].astype({'t': 'datetime64[ns]'}).values.tolist()))
def sm(q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); return np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
ROWS = []
def run(book, tf, tk, q):
    reg, lv, atr = sm(q); h, l, c, v = (q[k].values.astype(float) for k in ('high', 'low', 'close', 'volume'))
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        t = q.index[i]
        if (book, tf, tk, t) not in KEEP or i < 21 or not atr[i] > 0: continue
        nx = np.where(reg[i + 1:] != 1)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; vm = np.median(v[i - 20:i]) or np.nan; row = dict(book=book, tf=tf, tk=tk, t=t, BARS=j - i, FV0=v[i] / vm)
        for k in (1, 2, 3):
            if j <= i + k or i + k >= len(c): row[f'ALIVE{k}'] = False; continue
            hh, ll = h[i + 1:i + k + 1], l[i + 1:i + k + 1]; rg = h[i + k] - l[i + k]
            row.update({f'ALIVE{k}': True, f'PR{k}': (c[i + k] - c[i]) / atr[i], f'PV{k}': v[i + 1:i + k + 1].mean() / vm, f'PRG{k}': (hh.max() - ll.min()) / atr[i],
                        f'PCL{k}': (c[i + k] - l[i + k]) / rg if rg > 0 else .5, f'PHI{k}': (hh.max() - c[i]) / atr[i], f'PLO{k}': (c[i] - ll.min()) / atr[i],
                        f'REM{k}': h[i + k + 1:j + 1].max() / c[i + k] - 1, f'MON{k}': c[j] / c[i + k] - 1})
        ROWS.append(row)
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    run('lc', '15m', tk, EM.resample(b, '15m', 'pre')); run('lc', '1h', tk, EM.resample(b, '1h', 'pre'))
Hh = pickle.load(open('/home/claude/data833/h1.pkl', 'rb'))
for tk, b in Hh.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index
    run('sc', '1h', tk, EM.resample(b, '1h', 'rth')); run('sc', '4h', tk, EM.resample(b, '4h', 'rth'))
P = pd.DataFrame(ROWS); P.to_pickle('/home/claude/data833/r857_post.pkl'); print(P.groupby(['book', 'tf']).size()); print(P.groupby(['book', 'tf'])[['ALIVE1', 'ALIVE2', 'ALIVE3']].mean().round(2))
