"""871: initial risk (flip close -> vector stop) per flip (IDEOLOGY 871)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs')
import expmove as EM
from vector_core import BREAK_ATR
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
KEEP = set(map(tuple, pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't']].astype({'t': 'datetime64[ns]'}).values.tolist())); ROWS = []
def run(book, tf, tk, q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float); c = q.close.values
    for i in np.where((reg == 1) & (np.r_[0, reg[:-1]] != 1))[0]:
        if (book, tf, tk, q.index[i]) in KEEP: ROWS.append(dict(book=book, tf=tf, tk=tk, t=q.index[i], risk=(c[i] - (lv[i] - BREAK_ATR * atr[i])) / c[i]))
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
R = pd.DataFrame(ROWS); R.to_pickle('/home/claude/data833/r871_risk.pkl'); print(R.groupby(['book', 'tf']).risk.describe().round(4))
