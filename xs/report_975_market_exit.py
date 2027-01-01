"""975 (declared): market-break exit by timeframe and benchmark."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
T = pd.read_pickle('/home/claude/data938/t974c.pkl').reset_index(drop=True)
SEC = json.load(open('/home/claude/wt_main/sp500_sectors.json')); ETF = {'Information Technology': 'XLK', 'Communication Services': 'XLC', 'Consumer Discretionary': 'XLY', 'Consumer Staples': 'XLP', 'Energy': 'XLE',
                                                                        'Financials': 'XLF', 'Health Care': 'XLV', 'Industrials': 'XLI', 'Real Estate': 'XLRE', 'Utilities': 'XLU'}
TECH = {k for k, v in SEC.items() if v == 'Information Technology'} | {'GOOGL', 'META', 'AMZN', 'TSLA'}
def rth15(sym):
    fs = sorted(glob.glob(SM.LSE + f'{sym}_*.parquet')); a = [SM.load(f) for f in fs if '_15m_' in f]; b = [SM.load(f) for f in fs if '_5m_' in f]
    parts = ([SM.agg(x, 15) for x in b]) + a; L = pd.concat(parts).sort_index(); return L[~L.index.duplicated(keep='first')]
BM = {}
for sym in ('SPY', 'QQQ'):
    L = rth15(sym); HT = M.htf_frames(L, ('1h', '4h', 'D'))
    for tf, X in HT.items():
        rg, *_ = M.vec(X); st = X.index.values; ln = {'1h': 60, '4h': 240, 'D': None}[tf]
        end = np.minimum(st + np.timedelta64(ln, 'm'), (X.index.normalize() + pd.Timedelta('16h')).values) if ln else (X.index.normalize() + pd.Timedelta('16h')).values
        BM[(sym, tf)] = (st, end, rg)
for etf in set(ETF.values()):
    r = json.load(open(f'/home/claude/data975/raw/{etf}_1d.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    X = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna()
    rg, *_ = M.vec(X); BM[(etf, 'D')] = (X.index.values, (X.index + pd.Timedelta('16h')).values, rg)
def exit_for(bm, t, ex):
    st, end, rg = bm; p = np.searchsorted(st, np.datetime64(t), side='right') - 2           # last completed bar at entry
    if p < 0 or rg[p] != 1: return None
    fl = np.where((rg[p + 1:] == -1) & (np.r_[rg[p:-1]][:len(rg) - p - 1] == 1))[0]      # first flip to bear after entry
    fl = np.where(rg[p + 1:] == -1)[0]
    if not len(fl): return None
    q = p + 1 + fl[0]; te = pd.Timestamp(end[q])
    return te if te < ex else None
VAR = {'SPY 1h': lambda tk: ('SPY', '1h'), 'SPY 4h': lambda tk: ('SPY', '4h'), 'SPY D': lambda tk: ('SPY', 'D'),
       'QQQ-tech 1h': lambda tk: ('QQQ' if tk in TECH else 'SPY', '1h'), 'QQQ-tech 4h': lambda tk: ('QQQ' if tk in TECH else 'SPY', '4h'), 'QQQ-tech D': lambda tk: ('QQQ' if tk in TECH else 'SPY', 'D'),
       'QQQ-all 1h': lambda tk: ('QQQ', '1h'), 'QQQ-all 4h': lambda tk: ('QQQ', '4h'), 'QQQ-all D': lambda tk: ('QQQ', 'D'), 'sector D': lambda tk: (ETF.get(SEC.get(tk, ''), 'SPY'), 'D')}
R = {k: (np.array(T.ret_X1.values, float), np.array(T.peak_X1.values, float), np.zeros(len(T))) for k in VAR}
for tk, g in T.groupby('tk'):
    L = SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]); ce = (L.index + pd.Timedelta('5min')).values; c, h = L.close.values, L.high.values; ix = L.index
    for i, r in g.iterrows():
        j = ix.get_loc(r.t)
        for k, fn in VAR.items():
            key = fn(tk)
            if key not in BM: continue
            te = exit_for(BM[key], r.t, r.exit_X1)
            if te is None: continue
            k2 = np.searchsorted(ce, np.datetime64(te), side='right') - 1                  # last stock 5m bar ending at/before the benchmark bar's end
            if k2 <= j: continue
            R[k][0][i] = c[k2] / r.c - 1; R[k][1][i] = h[j + 1:k2 + 1].max() / r.c - 1; R[k][2][i] = 1
# X2 + SPY D
x2 = np.array(T.ret_X2.values, float); R['X2 + SPY D'] = (np.where((R['SPY D'][2] == 1) & (T.hold_X2.values * 0 == 0) & (R['SPY D'][0] != T.ret_X1.values), np.nan, x2), T.peak_X2.values.astype(float), R['SPY D'][2])
# for X2 + SPY D take whichever exit comes first: approximate by the SPY exit when it triggered and X2 had not yet exited (X2 hold >= SPY exit hold is unknown here -> use SPY exit time vs X2 exit time)
B7 = pd.read_pickle('/home/claude/data938/b967.pkl')[['tk', 't', 'exit_X2']]; T = T.merge(B7, on=['tk', 't'], how='left', suffixes=('', '_b'))
ex2 = T.exit_X2 if 'exit_X2' in T else T.exit_X2_b
spy_t = []
for i, r in T.iterrows():
    te = exit_for(BM[('SPY', 'D')], r.t, r.exit_X1); spy_t.append(te)
spy_t = pd.Series(spy_t); use_spy = spy_t.notna() & (spy_t < pd.to_datetime(ex2)) & (R['SPY D'][2] == 1)
R['X2 + SPY D'] = (np.where(use_spy, R['SPY D'][0], x2), np.where(use_spy, R['SPY D'][1], T.peak_X2.values.astype(float)), use_spy.values.astype(float))
T['yr'] = T.t.dt.year; T['per'] = np.where(T.yr <= 2021, '2018-21', '2022+')
def st(r, p): return dict(win=(r > 0).mean(), pk=np.median(p), mean=r.mean(), lr=lr(r).mean(), w5=np.quantile(r, .05), big=(r <= BIG).mean())
def fs(d): return f"win {d['win']:4.0%} peak {d['pk']:+6.2%} mean {d['mean']:+6.2%} log {d['lr']:+6.2%} worst5% {d['w5']:+6.1%} big {d['big']:5.1%}"
base = {p: st(T[T.per == p].ret_X1.values, T[T.per == p].peak_X1.values) for p in ('2018-21', '2022+')}
print(f"975 MARKET-BREAK EXIT by timeframe / benchmark, {len(T):,} tree trades. Base X1: " + ' | '.join(f"{p} {fs(base[p])}" for p in base))
rows = []
for k, (r, p, hit) in R.items():
    d = {pp: st(r[(T.per == pp).values], p[(T.per == pp).values]) for pp in base}; ok = all(d[pp]['big'] < base[pp]['big'] and d[pp]['lr'] >= base[pp]['lr'] for pp in base)
    ne = 0; es = []
    for e, g in T.groupby('era', observed=True):
        m = T.index.isin(g.index); a, b = st(r[m], p[m]), st(g.ret_X1.values, g.peak_X1.values); q = a['big'] < b['big'] and a['lr'] >= b['lr']; ne += q; es.append(f"{e} {a['big']:.1%}/{a['lr']:+.2%}{'*' if q else ''}")
    rows.append((k, ok and ne >= 4, ne, d, hit.mean(), es, st(r, p)))
for k, v, ne, d, hr, es, al in rows:
    print(f"\n  {k:12s} triggers {hr:4.0%} -> {'PASS' if v else 'fail'} ({ne}/5)   all: {fs(al)}\n     " + '\n     '.join(f"{pp}: {fs(d[pp])}" for pp in d) + "\n     eras (big / log): " + ' ; '.join(es))
print("\n  summary (all years): " + ' | '.join(f"{k} big {al['big']:.1%} log {al['lr']:+.2%} win {al['win']:.0%}{' PASS' if v else ''}" for k, v, ne, d, hr, es, al in rows))
