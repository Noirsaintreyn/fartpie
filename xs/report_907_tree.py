"""907 build (declared in IDEOLOGY before results): market tree node features + the two flip tables with how-far (MFE in daily ATRs).
Run from the repo root: python3 xs/report_907_tree.py   -> /home/claude/data907/out/flips907.pkl"""
import sys, glob, os, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_689_reversal_regime import SP
B = '/home/claude/data907/bars/'; LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; OUT = '/home/claude/data907/out/'
TOP = {'NQ': 'NQ_F', 'ES': 'ES_F', 'TNX': '_TNX', 'CL': 'CL_F', 'GC': 'GC_F'}
SECT = {'SMH': ['AMD', 'AVGO', 'LRCX', 'MU', 'NVDA', 'QCOM', 'SMCI'], 'IGV': ['ADBE', 'CRM', 'CRWD', 'MSFT', 'ORCL', 'PANW', 'PLTR', 'APP'],
        'XLK': ['AAPL', 'IBM', 'ENPH'], 'XLC': ['GOOGL', 'META', 'NFLX', 'DIS'], 'XLY': ['AMZN', 'TSLA', 'HD', 'LULU', 'MCD', 'SBUX', 'CMG', 'BKNG', 'ABNB', 'CVNA', 'WYNN', 'PENN'],
        'XLP': ['COST', 'WMT', 'TGT', 'DLTR'], 'XLF': ['JPM', 'GS', 'C', 'COIN', 'HOOD', 'PYPL'], 'XLE': ['OXY'], 'XLV': ['LLY', 'UNH'], 'XLI': ['BA', 'CAT', 'FDX', 'GEV', 'LMT', 'UPS', 'UBER']}
S2SEC = {s: k for k, v in SECT.items() for s in v}; SEC2IDX = {k: ('NQ' if k in ('SMH', 'IGV', 'XLK', 'XLC', 'XLY') else 'ES') for k in SECT}
def vec_feats(df, nmin=5, look=20):
    """vector state, e = (close - level)/ATR, wave room = median Emax of last `look` completed bull phases - e (bear: room = e, negative)."""
    regs, lv, atr, fl = run_state_machine(df[['high', 'low', 'close']]); c = df.close.values; e = (c - lv) / atr
    room = np.full(len(c), np.nan); em, cur = [], np.nan
    for i in range(len(c)):
        if regs[i] == 1:
            cur = e[i] if np.isnan(cur) else max(cur, e[i])
            if len(em) >= nmin: room[i] = np.median(em[-look:]) - e[i]
        else:
            if not np.isnan(cur): em.append(cur); cur = np.nan
            room[i] = e[i] if regs[i] == -1 else np.nan
    return pd.DataFrame({'st': regs, 'lv': lv, 'atr': atr, 'e': e, 'room': room, 'atrp': atr / c, 'close': c}, index=df.index), fl
def weekly(df):
    w = df.resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna(subset=['close']); return w
def yz(df, n=20):
    o, h, l, c = np.log(df.open), np.log(df.high), np.log(df.low), np.log(df.close); co = o - c.shift(1); oc = c - o
    rs = (h - c) * (h - o) + (l - c) * (l - o); k = .34 / (1.34 + (n + 1) / (n - 1))
    return np.sqrt(co.rolling(n).var() + k * oc.rolling(n).var() + (1 - k) * rs.rolling(n).mean()) * np.sqrt(252)
D = {}
for nm in list(TOP) + list(SECT) + sorted(S2SEC):
    f = B + (TOP.get(nm, nm)) + '_1d.parquet'
    if os.path.exists(f): D[nm] = pd.read_parquet(f)
print('daily nodes', len(D), 'missing:', [s for s in list(TOP) + list(SECT) + sorted(S2SEC) if s not in D])
NF, WF = {}, {}
for nm, df in D.items():
    NF[nm], _ = vec_feats(df); WF[nm], _ = vec_feats(weekly(df))
RET = pd.DataFrame({nm: D[nm].close.pct_change() for nm in D})
def rbeta(y, x, n=60): return (y.rolling(n).cov(x) / x.rolling(n).var())
BETA_SS = {s: rbeta(RET[s], RET[S2SEC[s]]) for s in S2SEC if s in RET and S2SEC[s] in RET}
BETA_SI = {k: rbeta(RET[k], RET[SEC2IDX[k]]) for k in SECT}
# daily tree table per stock, known at that day's close (consumers shift to the prior close)
rows = []
for s in sorted(S2SEC):
    if s not in NF: continue
    k = S2SEC[s]; ix = SEC2IDX[k]; X = pd.DataFrame(index=NF[s].index)
    for nm in TOP: X[nm + '_st'] = NF[nm].st.reindex(X.index, method='ffill'); X[nm + '_e'] = NF[nm].e.reindex(X.index, method='ffill'); X[nm + '_room'] = NF[nm].room.reindex(X.index, method='ffill')
    X['NQ_wst'] = WF['NQ'].st.reindex(X.index, method='ffill'); X['ES_wst'] = WF['ES'].st.reindex(X.index, method='ffill')
    X['sec_st'] = NF[k].st.reindex(X.index, method='ffill'); X['sec_room'] = NF[k].room.reindex(X.index, method='ffill'); X['sec_atrp'] = NF[k].atrp.reindex(X.index, method='ffill')
    X['idx_room'] = X[ix + '_room']; X['idx_atrp'] = NF[ix].atrp.reindex(X.index, method='ffill')
    X['own_st'] = NF[s].st; X['own_e'] = NF[s].e; X['own_room'] = NF[s].room; X['own_atrp'] = NF[s].atrp
    X['own_wst'] = WF[s].st.reindex(X.index, method='ffill'); X['own_wroom'] = WF[s].room.reindex(X.index, method='ffill')
    X['b_ss'] = BETA_SS[s].reindex(X.index); X['b_si'] = BETA_SI[k].reindex(X.index)
    X['sec_pass'] = X.sec_room * X.sec_atrp * X.b_ss / X.own_atrp                           # sector room in the stock's ATRs
    X['idx_pass'] = X.idx_room * X.idx_atrp * X.b_si * X.b_ss / X.own_atrp                  # index room through the sector
    X['yz20'] = yz(D[s]); X['tk'] = s; X['sector'] = k; X['index'] = ix; rows.append(X)
TREE = pd.concat(rows).rename_axis('day').reset_index()
TREE.to_pickle(OUT + 'tree_daily907.pkl'); print('tree rows', len(TREE), TREE.day.min().date(), TREE.day.max().date())
# ---------------- flip table 1: live book candidates (15m / 1h tracks), how far from LSE 15m bars
C = pd.read_pickle(SP + 't713A.pkl')['T']; C = C[C.tk.isin(S2SEC)].copy()
def lse(tk):
    fs = sorted(glob.glob(LSE + f'{tk}_15m_*.parquet'))
    if not fs: return None
    x = pd.read_parquet(fs[-1]); x['t'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    x = x.drop_duplicates('t').set_index('t').sort_index(); m = x.index.hour * 60 + x.index.minute; return x[(m >= 240) & (m <= 1185)]
out = []
for tk, g in C.groupby('tk'):
    x = lse(tk)
    if x is None: continue
    rth = x[(x.index.hour * 60 + x.index.minute >= 570) & (x.index.hour * 60 + x.index.minute < 960)]
    dd = rth.groupby(rth.index.normalize()).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
    dv, _ = vec_feats(dd); atr_prior = dv.atr.shift(1); close_prior = dd.close.shift(1)
    T = x.index.values; H = x.high.values; Cc = x.close.values
    for r in g.itertuples():
        i0 = np.searchsorted(T, np.datetime64(r.entry - pd.Timedelta('15min'))); i1 = np.searchsorted(T, np.datetime64(r.exit - pd.Timedelta('15min')))
        if i0 >= len(T) or i1 >= len(T) or T[i0] != np.datetime64(r.entry - pd.Timedelta('15min')): continue
        ep = Cc[i0]; mfe = (H[i0 + 1:i1 + 1].max() - ep) if i1 > i0 else 0.0; d0 = pd.Timestamp(r.entry).normalize()
        a = atr_prior.get(d0, np.nan); xp = Cc[i1] if T[i1] == np.datetime64(r.exit - pd.Timedelta('15min')) else np.nan
        out.append(dict(tk=tk, h1=r.h1, entry=r.entry, exit=r.exit, ret=r.ret, ep=ep, xp=xp, mfe_atr=mfe / a if a > 0 else np.nan, ATRP15=r.ATRP15, RVOL15=r.RVOL15,
                        TOOK=np.nan, RATIO=r.RATIO, day=d0))
F1 = pd.DataFrame(out); F1['ret_chk'] = F1.xp / F1.ep - 1
print('book flips', len(F1), 'of', len(C), '| corr(ret, own exit/entry)', round(F1[['ret', 'ret_chk']].corr().iloc[0, 1], 3), '| median MFE_ATR', round(F1.mfe_atr.median(), 2))
# prior-close tree features (the last daily close before the entry day)
TREE['day'] = TREE.day.astype('datetime64[ns]'); TR = TREE.sort_values('day'); F1['day'] = F1.day.astype('datetime64[ns]'); F1 = F1.sort_values('day')
F1 = pd.merge_asof(F1, TR.assign(day=TR.day + pd.Timedelta('1D')).drop(columns=['sector', 'index']).rename(columns={'day': 'tday'}), left_on='day', right_on='tday', by='tk', direction='backward')
F1['track'] = np.where(F1.h1, '1h', '15m')
# ---------------- flip table 2: daily bull flips from daily bars (entry at the flip-day close, exit at the bear flip close)
out = []
for s in sorted(S2SEC):
    if s not in D: continue
    df = D[s]; regs, lv, atr, fl = run_state_machine(df[['high', 'low', 'close']]); c = df.close.values; h = df.high.values; v = df.volume.values; idx = df.index
    bears = [i for i, d in fl if d == -1]
    for i, d in fl:
        if d != 1 or idx[i] < pd.Timestamp('2018-01-01'): continue
        nx = [j for j in bears if j > i]; j = nx[0] if nx else None
        mfe = (h[i + 1:(j if j is not None else len(c) - 1) + 1].max() - c[i]) if (j is None and i + 1 < len(c)) or (j is not None and j > i) else 0.0
        rv = v[i] / np.median(v[max(0, i - 20):i]) if i > 20 else np.nan
        out.append(dict(tk=s, entry=idx[i], exit=idx[j] if j is not None else pd.NaT, open_trade=j is None, ret=(c[j] / c[i] - 1) if j is not None else np.nan, ep=c[i],
                        mfe_atr=mfe / atr[i] if atr[i] > 0 else np.nan, ATRP15=atr[i] / c[i], RVOL15=rv, day=idx[i]))
F2 = pd.DataFrame(out); F2['day'] = F2.day.astype('datetime64[ns]'); F2 = F2.sort_values('day')
F2 = pd.merge_asof(F2, TR.assign(day=TR.day + pd.Timedelta('1D')).drop(columns=['sector', 'index']).rename(columns={'day': 'tday'}), left_on='day', right_on='tday', by='tk', direction='backward')
F2['track'] = 'daily'
print('daily flips', len(F2), 'open', int(F2.open_trade.sum()), '| median MFE_ATR (closed)', round(F2[~F2.open_trade].mfe_atr.median(), 2))
# macro regime (prior month's row)
MR = pd.read_pickle('/home/claude/data867/regimes_sectors.pkl')[['QUAD', 'FED', 'CURVE', 'SLOPE', 'CREDIT']]
for F in (F1, F2):
    pm = (F.day.dt.to_period('M') - 1).dt.to_timestamp(); F[['QUAD', 'FED', 'CURVE', 'SLOPE', 'CREDIT']] = MR.reindex(pm).values
pd.to_pickle(dict(F1=F1, F2=F2), OUT + 'flips907.pkl'); print('saved', OUT + 'flips907.pkl', '| F1 cols', len(F1.columns))
