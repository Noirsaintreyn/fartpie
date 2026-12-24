"""859: market context at each flip (IDEOLOGY 859)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs')
import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl')
def dn(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index); return z.sort_index()
def sm(q):
    reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); return np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
x = pd.read_parquet('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/SPY_15m_2018-01-01_2026-08-15.parquet'); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
SPYQ = {('lc', '15m'): EM.resample(b, '15m', 'pre'), ('lc', '1h'): EM.resample(b, '1h', 'pre'), ('sc', '1h'): EM.resample(b, '1h', 'rth'), ('sc', '4h'): EM.resample(b, '4h', 'rth')}
MK = {}
for key, q in SPYQ.items():
    reg, lv, atr = sm(q); ch = np.r_[True, reg[1:] != reg[:-1]]; last = np.maximum.accumulate(np.where(ch, np.arange(len(reg)), 0))
    day = q.index.normalize(); op = q.groupby(day).open.transform('first').values
    MK[key] = pd.DataFrame({'MKT_REG': reg, 'MKT_POS': (q.close.values - lv) / atr, 'MKT_AGE': np.arange(len(reg)) - last, 'MKT_DAYRET': q.close.values / op - 1}, index=q.index)
def dreg(z):
    reg, lv, atr = sm(z); r = pd.DataFrame({'MKT_D': reg, 'R5m': z.close.pct_change(5).values, 'R20m': z.close.pct_change(20).values}, index=z.index.normalize()); return r.shift(1)   # as of prior close
DM = {'lc': dreg(dn(D6['SPY'])), 'sc': dreg(dn(D6['IWM']))}
F = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; F['t'] = pd.to_datetime(F.t)
CF = F.groupby(['book', 'tf', 't']).side.agg(nb=lambda s: (s == 1).sum(), ns=lambda s: (s == -1).sum()).reset_index()
act = F.assign(m=F.t.dt.to_period('M')).groupby(['book', 'tf', 'm']).tk.nunique().rename('act').reset_index()
CF = CF.assign(m=CF.t.dt.to_period('M')).merge(act, on=['book', 'tf', 'm']); CF['COFLIP_B'] = CF.nb / CF.act; CF['COFLIP_S'] = CF.ns / CF.act
R = pd.read_pickle('/home/claude/data833/r856_room.pkl')[['book', 'tf', 'tk', 't', 'DAYOPEN']]; R['t'] = pd.to_datetime(R.t)
out = []
for (book, tf), L in F[F.side == 1].groupby(['book', 'tf']):
    L = L[['book', 'tf', 'tk', 't', 'R5', 'R20', 'ATRP']].copy()
    L = L.merge(MK[(book, tf)], left_on='t', right_index=True, how='left')
    L['d'] = L.t.dt.normalize(); L = L.merge(DM[book], left_on='d', right_index=True, how='left')
    L = L.merge(CF[CF.book.eq(book) & CF.tf.eq(tf)][['t', 'COFLIP_B', 'COFLIP_S']], on='t', how='left').merge(R[R.book.eq(book) & R.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    L['RS5'] = L.R5 - L.R5m; L['RS20'] = L.R20 - L.R20m
    L['RSD'] = L.DAYOPEN - L.MKT_DAYRET / (L.ATRP / 100 if L.ATRP.median() > .5 else L.ATRP)   # stock move since the open minus SPY's, in the stock's daily ATR
    out.append(L[['book', 'tf', 'tk', 't', 'MKT_REG', 'MKT_POS', 'MKT_AGE', 'MKT_D', 'COFLIP_B', 'COFLIP_S', 'RS5', 'RS20', 'RSD']])
M = pd.concat(out); M.to_pickle('/home/claude/data833/r859_mkt.pkl')
print(M.groupby(['book', 'tf'])[['MKT_REG', 'MKT_D', 'COFLIP_B', 'RS5', 'RSD']].describe().T.round(3).to_string()); print(F.ATRP.describe())
