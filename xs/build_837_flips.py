"""837 data (bull AND bear flips, sequence in ATR units): the 834 flips again, plus new inputs (Amihud, VIX term, bars since the last flip, bear-leg length / depth) and the 32-bar pre-flip sequence."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl')
VX = pd.read_pickle('/home/claude/data833/vix836.pkl'); VX.index = pd.to_datetime(VX.index).tz_localize(None) if VX.index.tz is not None else pd.to_datetime(VX.index)
VF = pd.DataFrame(dict(VIX=np.log(VX['^VIX']), VTS=np.log(VX['^VIX'] / VX['^VIX3M']), V9=np.log(VX['^VIX9D'] / VX['^VIX']))).dropna()
SEQ = 32; SIDE = sys.argv[1] if len(sys.argv) > 1 else 'both'
def dnorm(z):
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']].dropna(); z.index = pd.to_datetime(z.index)
    if getattr(z.index, 'tz', None) is not None: z.index = z.index.tz_localize(None)
    return z.sort_index()
def dfeat2(z):
    DF = EM.daily_feats(z); r = z.close.pct_change().abs(); dv = (z.close * z.volume).replace(0, np.nan)
    DF['AMI'] = np.log((r / dv).rolling(20).mean() * 1e9 + 1e-12); return DF
def flips2(q, DF, mx=None, mdv=None, side=1):
    if len(q) < 80: return [], []
    reg, lv, atr, _ = run_sm(q); reg, lv, atr = np.asarray(reg), np.asarray(lv, float), np.asarray(atr, float)
    o, h, l, c, v = (q[k].values.astype(float) for k in ('open', 'high', 'low', 'close', 'volume'))
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); iatr = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values
    vm = pd.Series(v).rolling(20).median().shift(1).values
    sq = np.c_[(c - pc) / iatr, (h - l) / iatr, np.log((v + 1) / (vm + 1)), (c - lv) / atr, reg.astype(float)]
    rows, seqs = [], []; dfi = DF.index; fl = np.where((reg == side) & (np.r_[0, reg[:-1]] != side))[0]; last_fl = -10**9
    for i in fl:
        prev = last_fl; last_fl = i
        if i < 60 or (mx and c[i] >= mx): continue
        nx = np.where(reg[i + 1:] != side)[0]
        if not len(nx): continue
        j = i + 1 + nx[0]; k = dfi.searchsorted(q.index[i].normalize(), 'left') - 1
        if k < 0: continue
        d = DF.iloc[k]
        if mdv and not (d.DV >= mdv): continue
        bs = i - 1
        while bs > 0 and reg[bs] != side: bs -= 1                                # last bar of the same state before the opposite leg
        bl = i - 1 - bs; ll = (l[bs + 1:i].min() if side == 1 else h[bs + 1:i].max()) if bl > 0 else (l[i] if side == 1 else h[i])
        vk = VF.index.searchsorted(q.index[i].normalize(), 'left') - 1
        vv = VF.iloc[vk].to_dict() if vk >= 0 else dict(VIX=np.nan, VTS=np.nan, V9=np.nan)
        s = sq[i - SEQ + 1:i + 1]; s = np.nan_to_num(np.clip(s, -20, 20))
        rows.append(dict(t=q.index[i], exit=q.index[j], px=c[i], run=(h[i + 1:j + 1].max() / c[i] - 1) if side == 1 else (c[i] / l[i + 1:j + 1].min() - 1), pnl=(c[j] / c[i] - 1) * side, side=side, **d[EM.DFEAT + ['AMI']].to_dict(),
                         FRNG=(h[i] - l[i]) / iatr[i] if iatr[i] > 0 else np.nan, FVOL=v[i] / vm[i] if vm[i] > 0 else np.nan, HOUR=q.index[i].hour + q.index[i].minute / 60,
                         DIST=(c[i] - lv[i]) / atr[i] if atr[i] > 0 else np.nan, TSF=np.log1p(i - prev) if prev > 0 else np.nan, BLEN=np.log1p(bl), BDD=np.log(c[i] / ll), **vv))
        seqs.append(s.astype(np.float32))
    return rows, seqs
def run_sm(q): return EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))
R, Q = [], []
def add(rows, seqs, **kw):
    for r, s in zip(rows, seqs): R.append({**r, **kw}); Q.append(s)
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6: continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]; DF = dfeat2(dnorm(D6[tk]))
    for tf in ('15m', '1h'):
        for sd in (1, -1): add(*flips2(EM.resample(b, tf, 'pre'), DF, side=sd), book='lc', tf=tf, tk=tk)
H = pickle.load(open('/home/claude/data833/h1.pkl', 'rb')); ALL = {**D7, **FR}
for tk, b in H.items():
    if b is None or len(b) < 200 or tk not in ALL: continue
    b = b.copy(); b.index = pd.to_datetime(b.index); b.index = b.index.tz_localize(None) if b.index.tz is not None else b.index; DF = dfeat2(dnorm(ALL[tk]))
    for tf in ('1h', '4h'):
        for sd in (1, -1): add(*flips2(EM.resample(b, tf, 'rth'), DF, 5.0, 5e5, side=sd), book='sc', tf=tf, tk=tk)
A = pd.DataFrame(R); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); SQ = np.stack(Q)
pickle.dump(dict(A=A, SQ=SQ), open('/home/claude/data833/flips837.pkl', 'wb'), protocol=4)
print(A.groupby(['book', 'tf', 'side']).size().to_dict(), SQ.shape)
