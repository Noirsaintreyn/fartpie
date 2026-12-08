"""Report 657 (declared in IDEOLOGY.md 657)."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
W = pd.read_pickle(SP + 'ext/wide_daily_ohlcv.pkl')
P = pd.concat([pd.read_parquet(SP + 'lse_daily_pool.parquet'), pd.read_parquet(SP + 'lse_daily_54.parquet')]); P['ts'] = pd.to_datetime(P.ts); P['ts'] = P.ts.dt.tz_localize(None) if P.ts.dt.tz is not None else P.ts
P = P.drop_duplicates(['symbol', 'ts']).sort_values(['symbol', 'ts'])
DATA = {}
for tk, q in P.groupby('symbol'): DATA[tk] = q.set_index('ts')[['open', 'high', 'low', 'close', 'volume']]
for tk, q in W.items():
    if tk not in DATA: q = q.copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index); DATA[tk] = q[['open', 'high', 'low', 'close', 'volume']]
M = pd.read_parquet(SP + 'macro_daily.parquet'); M['ts'] = pd.to_datetime(M.ts)
IDX = {s: g.set_index('ts')[['open', 'high', 'low', 'close', 'volume']] for s, g in M[M.symbol.isin(['SPY', 'QQQ', 'IWM', 'RSP'])].groupby('symbol')}
n5 = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); n5['dt'] = pd.to_datetime(n5.dt); n5 = n5.set_index('dt'); r = n5[(n5.index.time >= pd.Timestamp('09:30').time()) & (n5.index.time < pd.Timestamp('16:00').time())]
IDX['NQ'] = r.groupby(r.index.normalize()).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
SIC = pd.read_csv(SP + 'ext/sic.csv'); SIC['s2'] = pd.to_numeric(SIC.sic.astype(str).str[:2], errors='coerce'); SIC = SIC.set_index('tk').s2
def sector(s2):
    if s2 != s2: return 'UNKNOWN'
    s2 = int(s2)
    if s2 in (28, 80, 38, 87): return 'HEALTH'
    if s2 in (35, 36, 73, 48, 37): return 'TECH/COMM/AUTO'
    if s2 in (13, 29): return 'ENERGY'
    if s2 in (10, 12, 14, 33): return 'MINING/METALS'
    if 60 <= s2 <= 67: return 'FIN/REIT'
    if s2 == 49: return 'UTIL'
    if 52 <= s2 <= 59 or 20 <= s2 <= 23 or s2 in (70, 78, 79): return 'CONSUMER'
    return 'OTHER'
NDX = {'AAPL','MSFT','NVDA','AMZN','META','GOOGL','GOOG','TSLA','AVGO','NFLX','AMD','COST','ADBE','CSCO','PEP','INTC','QCOM','TXN','AMAT','MU','LRCX','PYPL','SBUX','INTU','BKNG','ISRG','MRVL','PANW','CRWD','ABNB','PLTR','KLAC','ADI','GILD','AMGN','REGN','VRTX','MDLZ','CMCSA','TMUS','HON','ADP','CDNS','SNPS','FTNT','MELI','ORLY','MAR','CTAS','DDOG','ZS','TEAM','WDAY','ROP','ASML','ARM','APP','MSTR','SMCI','COIN','DASH','LULU'}
SPX = set(json.load(open('sp500_tickers.json'))); MS = set(l.strip().upper() for l in open('midsmall_universe.txt') if l.strip() and not l.startswith('#'))
G = pd.read_parquet(SP + 'greeks_daily.parquet'); G['d'] = pd.to_datetime(G.d); GAM = G.set_index(['tk', 'd']).gamma_net; OPT = set(G.tk)
def events(tk, q, is_index=False):
    q = q.dropna(subset=['close']); q = q[q.close > 0]
    if len(q) < 300: return []
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); cl = q.close.values; op = q.open.values; idx = q.index
    dv = pd.Series(cl * q.volume.values, index=idx).rolling(20).median().shift(1).values
    r = np.r_[np.nan, (cl[1:] - cl[:-1]) / a[:-1]]; g = np.r_[np.nan, (op[1:] - cl[:-1]) / a[:-1]]; st = np.r_[0, reg[:-1]]; pc = np.r_[np.nan, cl[:-1]]
    yr = idx.year; split = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test')
    pb = {s: (st[(split == s)] == 1).mean() for s in ('train', 'test')}
    thr = 2 if is_index else 3; out = []
    for i in range(260, len(q)):
        if not (a[i - 1] > 0) or st[i] == 0: continue
        big = abs(r[i]) >= thr; gp = abs(g[i]) >= 2
        if not (big or gp): continue
        if a[i - 1] / cl[i - 1] < 0.005 or abs(cl[i] / cl[i - 1] - 1) > 1.5 or (SPL.get(tk) is not None and np.min(np.abs((SPL[tk] - idx[i]).days)) <= 2): continue
        out.append((tk, idx[i], st[i], float(np.clip(r[i], -30, 30)), float(np.clip(g[i], -30, 30)), pc[i], dv[i], pb[split[i]]))
    return out
_sp = pd.read_pickle(SP + 'ext/splits_wide.pkl'); SPL = {}
for k, v in _sp.items():
    v = v[pd.to_numeric(v, errors='coerce') > 0] if len(v) else v
    if len(v): ix = pd.to_datetime(v.index); ix = ix.tz_localize(None) if ix.tz is not None else ix; ix = ix.normalize(); SPL[k] = ix[ix >= '2017-01-01'] if (ix >= '2017-01-01').any() else None
SPL = {k: v for k, v in SPL.items() if v is not None}
rows = []
for tk, q in DATA.items(): rows += events(tk, q)
for tk, q in IDX.items(): rows += events('IDX_' + tk, q, True)
E = pd.DataFrame(rows, columns=['tk', 't', 'st', 'r', 'g', 'pc', 'dv', 'pbull']); yr = E.t.dt.year
E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); E['mon'] = E.t.dt.to_period('M')
E['sec'] = [sector(SIC.get(t, np.nan)) for t in E.tk]; E['gam'] = [GAM.get((t, d - pd.Timedelta(days=1)), np.nan) if t in OPT else np.nan for t, d in zip(E.tk, E.t)]
spy = E[E.tk == 'IDX_SPY'].set_index('t').r
SPYR = IDX['SPY']; _rg, _lv, _a, _ = run_state_machine(SPYR[['high', 'low', 'close']]); _a = np.asarray(_a); spyr = pd.Series(np.r_[np.nan, (SPYR.close.values[1:] - SPYR.close.values[:-1]) / _a[:-1]], index=SPYR.index)
cnt = E[~E.tk.str.startswith('IDX_') & (E.r.abs() >= 3)].groupby('t').size(); nn = pd.Series({d: 0 for d in []})
alive = pd.Series(0, index=pd.DatetimeIndex(sorted(set().union(*[set(q.index) for q in DATA.values()]))))
for q in DATA.values(): alive.loc[q.index.intersection(alive.index)] += 1
share = (cnt / alive.reindex(cnt.index)).reindex(E.t).fillna(0).values
E['idio'] = (np.abs(spyr.reindex(E.t).fillna(0).values) < 1.5) & (share < 0.03)
E.to_pickle(SP + 'e657.pkl'); print(f'shock rows {len(E)} names {E.tk.nunique()}')
def report(S, col, thr, lab):
    S = S[S[col].abs() >= thr]
    if len(S) < 25: return f'  {lab:28s} n {len(S)} (too few)'
    sg = np.sign(S[col]); al = (S.st == sg).astype(float); ex = np.where(sg > 0, S.pbull, 1 - S.pbull)
    res = al - ex; gm = pd.Series(res.values, index=S.mon.values).groupby(level=0).sum(); z = res.sum() / np.sqrt((gm ** 2).sum())
    up = sg > 0; dn = sg < 0
    def d(mask): return (al[mask].mean() - ex[mask].mean()) * 100 if mask.sum() else np.nan
    tr = (S.split == 'train').values; te = ~tr
    eras = ' '.join(f"{e} {d((S.era == e).values):+.0f}" for e in ('18', '19-21', '22-23', '24-26'))
    net = (np.where(S.st == sg, 1, -1) * S[col].abs()).mean()
    return (f'  {lab:28s} n {len(S):5d} aligned {al.mean()*100:5.1f}% vs exp {ex.mean()*100:5.1f}% ({(al.mean()-ex.mean())*100:+5.1f}) [z {z:+.1f}] | up: long {al[up].mean()*100:.0f}% vs {ex[up].mean()*100:.0f}% | down: short {al[dn].mean()*100:.0f}% vs {ex[dn].mean()*100:.0f}% | train {d(tr):+.1f} test {d(te):+.1f} | era {eras} | net {net:+.2f} ATR')
stk = E[~E.tk.str.startswith('IDX_')]
SEG = [('ALL STOCKS', stk), ('SUB5 (screener gate)', stk[(stk.pc < 5) & (stk.dv >= 5e5)]), ('MIDSMALL book (px>=5)', stk[stk.tk.isin(MS) & (stk.pc >= 5)]),
       ('SP500 (large-cap universe)', stk[stk.tk.isin(SPX)]), ('SP500 tech/comm (NDX-ish)', stk[stk.tk.isin(SPX) & (stk.sec == 'TECH/COMM/AUTO')]),
       ('$vol < 20M', stk[stk.dv < 2e7]), ('$vol 20-200M', stk[(stk.dv >= 2e7) & (stk.dv < 2e8)]), ('$vol > 200M', stk[stk.dv >= 2e8]),
       ('NDX MEGA (fixed list)', stk[stk.tk.isin(NDX)]), ('OPTIONS univ (38)', stk[stk.tk.isin(OPT)]), ('OPTIONS neg gamma', stk[stk.tk.isin(OPT) & (stk.gam < 0)]), ('OPTIONS pos gamma', stk[stk.tk.isin(OPT) & (stk.gam > 0)])]
SEG += [(f'SECTOR {s}', stk[stk.sec == s]) for s in sorted(stk.sec.unique())]
for col, thr, lab in (('r', 3, 'DAY shocks >= 3 ATR'), ('r', 5, 'EXTREME >= 5 ATR'), ('g', 2, 'GAP >= 2 ATR')):
    print(f'\n===== {lab} (stocks) ====='); [print(report(S, col, thr, nm)) for nm, S in SEG]
    print(f'  --- IDIO only (stock-specific days) ---'); [print(report(S[S.idio], col, thr, nm)) for nm, S in SEG]
print('\n===== INDEXES (>= 2 ATR day, >= 2 ATR gap) =====')
for s in ('SPY', 'QQQ', 'IWM', 'RSP', 'NQ'):
    S = E[E.tk == 'IDX_' + s]; print(report(S, 'r', 2, f'{s} day')); print(report(S, 'g', 2, f'{s} gap'))
