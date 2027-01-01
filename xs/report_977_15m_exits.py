"""977 (declared): 15m-close exits below the 4h / 1h line, alone and with the SPY daily exit."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM
BIG = -.0644; lr = lambda x: np.log1p(np.clip(x, -.95, None))
T = pd.read_pickle('/home/claude/data938/t974c.pkl').reset_index(drop=True)
B7 = pd.read_pickle('/home/claude/data938/b967.pkl')[['tk', 't', 'exit_X2']].rename(columns={'exit_X2': 'ex2'}); T = T.merge(B7, on=['tk', 't'], how='left')
src = open('xs/report_975_market_exit.py').read(); i0 = src.index('def rth15'); i1 = src.index('VAR = {')
NS = {'np': np, 'pd': pd, 'glob': glob, 'M': M, 'SM': SM, 'json': __import__('json')}; exec("SEC = {}; ETF = {}\n" + src[i0:i1].replace("for etf in set(ETF.values()):", "for etf in []:"), NS)
BM, exit_for = NS['BM'], NS['exit_for']
res = {k: [np.array(T.ret_X1, float), np.array(T.peak_X1, float), np.array(T.exit_X1.values)] for k in ('E15_4h', 'E15_1h')}
hold = {k: np.array(T.hold_X1, float) for k in res}
for tk, g in T.groupby('tk'):
    L = SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]); HT = M.htf_frames(L, ('1h', '4h')); Q = SM.agg(L, 15)
    qi = Q.index.values; qc = Q.close.values; qend = qi + np.timedelta64(15, 'm'); c5, h5, ix5 = L.close.values, L.high.values, L.index
    lines = {}
    for tf in ('4h', '1h'):
        X = HT[tf]; rg, lv, at, _ = M.vec(X); p = np.searchsorted(X.index.values, qi, side='right') - 2; pp = np.clip(p, 0, None)
        lines[tf] = np.where((p >= 0) & (rg[pp] == 1), lv[pp] - .35 * at[pp], np.nan)
    for i, r in g.iterrows():
        j = ix5.get_loc(r.t); t_in_end = np.datetime64(r.t) + np.timedelta64(5, 'm'); a = np.searchsorted(qend, t_in_end, side='right')      # first 15m bar closing after the entry bar closes
        b = np.searchsorted(qend, np.datetime64(r.exit_X1), side='left')
        for tf, k in (('4h', 'E15_4h'), ('1h', 'E15_1h')):
            seg = qc[a:b] < lines[tf][a:b]
            if seg.any():
                q = a + int(np.argmax(seg)); te = qend[q]; je = np.searchsorted((ix5 + pd.Timedelta('5min')).values, te, side='right') - 1
                if je > j:
                    res[k][0][i] = qc[q] / r.c - 1; res[k][1][i] = h5[j + 1:je + 1].max() / r.c - 1; res[k][2][i] = te; hold[k][i] = je - j
# SPY daily exit times
spy_t = np.array([exit_for(BM[('SPY', 'D')], r.t, r.exit_X1) for r in T.itertuples()], dtype=object)
spy_r, spy_p = T.r_h2.values.astype(float), T.pk_h2.values.astype(float)
def combo(r, p, ex):
    use = np.array([s is not None and pd.Timestamp(s) < pd.Timestamp(e) for s, e in zip(spy_t, ex)]) & (T.h2_hit.values == 1); return np.where(use, spy_r, r), np.where(use, spy_p, p)
V = {'X1 (current)': (T.ret_X1.values, T.peak_X1.values), 'X2 (5m close < 4h line)': (T.ret_X2.values, T.peak_X2.values), 'E15_4h (15m close < 4h line)': tuple(res['E15_4h'][:2]),
     'E15_1h (15m close < 1h line)': tuple(res['E15_1h'][:2]), 'X1 + SPY D': (spy_r, spy_p), 'X2 + SPY D': combo(T.ret_X2.values, T.peak_X2.values, T.ex2.values),
     'E15_4h + SPY D': combo(*res['E15_4h']), 'E15_1h + SPY D': combo(*res['E15_1h'])}
def st(r, p): return dict(win=(r > 0).mean(), pk=np.median(p), mean=r.mean(), lr=lr(r).mean(), w5=np.quantile(r, .05), big=(r <= BIG).mean())
def fs(d): return f"win {d['win']:4.0%} peak {d['pk']:+6.2%} mean {d['mean']:+6.2%} log {d['lr']:+6.2%} worst5% {d['w5']:+6.1%} big {d['big']:5.1%}"
base = {p: st(T[T.per == p].ret_X1.values, T[T.per == p].peak_X1.values) for p in ('2018-21', '2022+')}
print(f"977 15m-CLOSE EXITS on {len(T):,} tree trades. Median hold: X1 {T.hold_X1.median() / 78:.1f}d, E15_4h {np.median(hold['E15_4h']) / 78:.1f}d, E15_1h {np.median(hold['E15_1h']) / 78:.1f}d")
for k, (r, p) in V.items():
    r, p = np.asarray(r, float), np.asarray(p, float); d = {pp: st(r[(T.per == pp).values], p[(T.per == pp).values]) for pp in base}
    ok = all(d[pp]['big'] < base[pp]['big'] and d[pp]['lr'] >= base[pp]['lr'] for pp in base); ne = 0; es = []
    for e, g in T.groupby('era', observed=True):
        m = T.index.isin(g.index); a, b = st(r[m], p[m]), st(g.ret_X1.values, g.peak_X1.values); q = a['big'] < b['big'] and a['lr'] >= b['lr']; ne += q; es.append(f"{e} {a['big']:.1%}/{a['lr']:+.2%}{'*' if q else ''}")
    tag = '' if k == 'X1 (current)' else f" -> {'PASS' if ok and ne >= 4 else 'fail'} ({ne}/5)"
    print(f"\n  {k}{tag}\n     all    {fs(st(r, p))}\n" + '\n'.join(f"     {pp:7s} {fs(d[pp])}" for pp in d) + "\n     eras (big / log): " + ' ; '.join(es))
