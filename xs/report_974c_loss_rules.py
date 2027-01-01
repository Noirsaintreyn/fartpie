"""974c (declared) loss-cutting rules + 974d H5 (no entries after 2 pm)."""
import sys, glob, math, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as SM, report_971_audit as A71
from itertools import permutations
from report_689_reversal_regime import SP
T = pd.read_pickle('/home/claude/data938/t974.pkl').reset_index(drop=True); BIG = -.0644
ed = pd.read_pickle('/home/claude/data902/earn.pkl'); e690 = pd.read_pickle(SP + 'earn690.pkl'); e690['acc'] = pd.to_datetime(e690.acc, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
sp = SM.load(glob.glob(SM.LSE + 'SPY_15m_*.parquet')[0]); SD = sp.groupby(sp.index.normalize()).agg(M.AGG); srg, *_ = M.vec(SD); srg = pd.Series(srg, index=SD.index)
PAT = {p: i for i, p in enumerate(permutations(range(4)))}
cols = {k: np.full(len(T), np.nan) for k in ('pe', 'jumps', 'yz', 'earn_ahead', 'r_h1b', 'pk_h1b', 'r_h2', 'pk_h2', 'h1b_hit', 'h2_hit')}
for tk, g in T.groupby('tk'):
    L = SM.load(glob.glob(f'{SM.LSE}{tk}_5m_2018-01-01_2026-09-*.parquet')[0]); c, h, l, o = (L[k].values.astype(float) for k in ('close', 'high', 'low', 'open')); n = len(L)
    r = np.r_[0, np.diff(np.log(c))]; w = np.lib.stride_tricks.sliding_window_view(r, 4); pid = np.array([PAT[tuple(np.argsort(x, kind='stable'))] for x in w])  # pattern ending at k+3
    oh = np.zeros((len(pid) + 1, 24)); oh[np.arange(1, len(pid) + 1), pid] = 1; cs = np.cumsum(oh, 0)
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); ia = pd.Series(tr).ewm(alpha=1 / 14, adjust=False).mean().values
    jmp = np.r_[0, (np.abs(np.diff(c)) > 3 * ia[:-1]).astype(float)]; jcs = np.cumsum(jmp)
    day = L.index.normalize(); D = L.groupby(day).agg(M.AGG); dix = D.index; dc = D.close
    oo = np.log(D.open / dc.shift()); cc = np.log(dc / D.open); rs = np.log(D.high / dc) * np.log(D.high / D.open) + np.log(D.low / dc) * np.log(D.low / D.open); k_ = .34 / (1.34 + 21 / 19)
    yz = np.sqrt(oo.rolling(20).var() + k_ * cc.rolling(20).var() + (1 - k_) * rs.rolling(20).mean()).shift(1)
    if tk in ed and isinstance(ed[tk], dict) and ed[tk].get('ed') is not None and len(ed[tk]['ed']): ts = pd.to_datetime(ed[tk]['ed'].index).tz_convert('America/New_York').tz_localize(None)
    else: ts = pd.DatetimeIndex(e690[e690.tk == tk].acc)
    late = (ts.hour * 60 + ts.minute) >= 960; rx = np.unique(np.where(late, np.searchsorted(dix.values, ts.normalize().values, side='right'), np.searchsorted(dix.values, ts.normalize().values, side='left'))); rx = rx[rx < len(dix)]
    pos = {t: i for i, t in enumerate(L.index)}
    for i, rr in g.iterrows():
        j = pos[rr.t]; ej = L.index.searchsorted(rr.exit_X1); ej = min(ej, n - 1)
        if j >= 100:
            a_, b_ = j - 95 - 3, j - 3 + 1; cnt = cs[b_] - cs[max(a_, 0)]; p = cnt / cnt.sum(); p = p[p > 0]; cols['pe'][i] = -(p * np.log(p)).sum() / math.log(24)
            cols['jumps'][i] = jcs[j] - jcs[j - 78]
        kd = dix.searchsorted(rr.t.normalize()); cols['yz'][i] = yz.iat[kd] if kd < len(yz) else np.nan
        nx = rx[rx > kd]; cols['earn_ahead'][i] = (nx[0] - kd) if len(nx) else 99
        ke = dix.searchsorted(rr.exit_X1.normalize())
        # H1b: at the close before an earnings reaction inside the hold, exit if losing
        cols['r_h1b'][i], cols['pk_h1b'][i], cols['h1b_hit'][i] = rr.ret_X1, rr.peak_X1, 0
        for rd in rx[(rx > kd) & (rx <= ke)]:
            pre = rd - 1; pc_ = dc.iat[pre]; t_pre = dix[pre] + pd.Timedelta('15h55min')
            if t_pre >= rr.exit_X1: break
            if pc_ < rr.c:
                je = L.index.searchsorted(t_pre, side='right') - 1; cols['r_h1b'][i] = pc_ / rr.c - 1; cols['pk_h1b'][i] = h[j + 1:je + 1].max() / rr.c - 1 if je > j else 0; cols['h1b_hit'][i] = 1
            break
        # H2: exit at the close of the day SPY's daily vector flips to bear (only if SPY daily was bull at the prior close)
        cols['r_h2'][i], cols['pk_h2'][i], cols['h2_hit'][i] = rr.ret_X1, rr.peak_X1, 0
        s0 = srg.index.searchsorted(rr.t.normalize()) - 1
        if s0 >= 0 and srg.iat[s0] == 1:
            seg = srg.iloc[s0 + 1:]; seg = seg[seg.index <= rr.exit_X1.normalize()]; fb = seg[seg == -1]
            if len(fb):
                d_ = fb.index[0]; t_c = d_ + pd.Timedelta('15h55min')
                if t_c < rr.exit_X1 and d_ in dix:
                    pc_ = dc.loc[d_]; je = L.index.searchsorted(t_c, side='right') - 1; cols['r_h2'][i] = pc_ / rr.c - 1; cols['pk_h2'][i] = h[j + 1:je + 1].max() / rr.c - 1 if je > j else 0; cols['h2_hit'][i] = 1
    print(tk, end=' ', flush=True)
for k, v in cols.items(): T[k] = v
T['yr'] = T.t.dt.year; T['per'] = np.where(T.yr <= 2021, '2018-21', '2022+'); T['era'] = pd.cut(T.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26']); T['wk'] = T.t.dt.to_period('W').astype(str)
T.to_pickle('/home/claude/data938/t974c.pkl'); TR = T.yr.between(2019, 2021)
lr = lambda x: np.log1p(np.clip(x, -.95, None))
def st(ret, pk):
    return dict(win=(ret > 0).mean(), peak=np.median(pk), mean=ret.mean(), lr=lr(ret).mean(), w5=np.quantile(ret, .05), big=(ret <= BIG).mean(), n=len(ret))
def fs(d): return f"win {d['win']:4.0%} peak {d['peak']:+6.2%} mean {d['mean']:+6.2%} log {d['lr']:+6.2%} worst5% {d['w5']:+6.1%} big-loss {d['big']:5.1%} (n {d['n']:5d})"
print(f"\n\n974c LOSS-CUTTING RULES on {len(T):,} tree trades (X1); big loss = <= {BIG:.2%}. Base: {fs(st(T.ret_X1.values, T.peak_X1.values))}")
def judge_skip(name, flag):
    """keep = not flagged. PASS: kept has lower big-loss rate AND mean log return not lower than the base, both periods, >= 4/5 eras; permutation p < .05 (flagged big-loss higher)."""
    ok = True; lines = []
    for p in ('2018-21', '2022+'):
        g = T[T.per == p]; k = g[~flag[g.index]]; b, kk = st(g.ret_X1.values, g.peak_X1.values), st(k.ret_X1.values, k.peak_X1.values); ok &= kk['big'] < b['big'] and kk['lr'] >= b['lr']
        lines.append(f"{p}: kept {fs(kk)} | base big {b['big']:.1%} log {b['lr']:+.2%} | flagged {fs(st(g[flag[g.index]].ret_X1.values, g[flag[g.index]].peak_X1.values)) if flag[g.index].sum() else 'n 0'}")
    ne = 0
    for e, g in T.groupby('era', observed=True):
        k = g[~flag[g.index]]; b, kk = st(g.ret_X1.values, g.peak_X1.values), st(k.ret_X1.values, k.peak_X1.values); ne += kk['big'] < b['big'] and kk['lr'] >= b['lr']
    t0, pn, pf = A71.maxT((T.ret_X1 <= BIG).values.astype(float), T.wk.values, flag.values[:, None], np.ones((len(T), 1), bool), np.array([1.0]), nperm=500)
    v = ok and ne >= 4 and pn[0] < .05
    print(f"\n  {name}: flags {flag.mean():.0%} -> {'PASS' if v else 'fail'} (eras {ne}/5, permutation p {pn[0]:.3f})\n    " + '\n    '.join(lines)); return v
def judge_exit(name, rcol, pcol, hit):
    ok = True; lines = []
    for p in ('2018-21', '2022+'):
        g = T[T.per == p]; b, x = st(g.ret_X1.values, g.peak_X1.values), st(g[rcol].values, g[pcol].values); ok &= x['big'] < b['big'] and x['lr'] >= b['lr']
        lines.append(f"{p}: rule {fs(x)} | base {fs(b)}")
    ne = 0; es = []
    for e, g in T.groupby('era', observed=True):
        b, x = st(g.ret_X1.values, g.peak_X1.values), st(g[rcol].values, g[pcol].values); q = x['big'] < b['big'] and x['lr'] >= b['lr']; ne += q; es.append(f"{e} big {x['big']:.1%} vs {b['big']:.1%}, log {x['lr']:+.2%} vs {b['lr']:+.2%}{'*' if q else ''}")
    hh = T[T[hit] == 1]; print(f"\n  {name}: triggers on {T[hit].mean():.0%} of trades (those trades: rule {hh[rcol].mean():+.2%} vs hold {hh.ret_X1.mean():+.2%}) -> {'PASS' if ok and ne >= 4 else 'fail'} (eras {ne}/5)\n    " + '\n    '.join(lines) + '\n    eras: ' + ' ; '.join(es))
res = {}
res['H1 earnings within 10 sessions'] = judge_skip('H1 skip if earnings reaction within 10 sessions', (T.earn_ahead >= 1) & (T.earn_ahead <= 10))
judge_exit('H1b exit before earnings when losing', 'r_h1b', 'pk_h1b', 'h1b_hit')
judge_exit('H2 exit when SPY daily vector flips bear', 'r_h2', 'pk_h2', 'h2_hit')
lc = T.loc[TR, 'line_pct'].quantile(.8); res['H3'] = judge_skip(f'H3 skip distance to the 4h line in the top fifth (> {lc:.1%})', T.line_pct > lc)
for c, lab in (('pe', 'permutation entropy'), ('jumps', 'jump count'), ('yz', 'Yang-Zhang 20d vol'), ('FRNG', 'flip-bar range / ATR')):
    cut = T.loc[TR, c].quantile(.8); res[c] = judge_skip(f'H4 skip {lab} top fifth (> {cut:.3g})', T[c] > cut)
cut = T.loc[TR, 'pe'].quantile(.2); res['pe_lo'] = judge_skip(f'H4 skip LOW permutation entropy fifth (< {cut:.3g})', T.pe < cut)
# 974d H5
print("\n974d H5: entries at/after 14:00 ET vs before (declared: late worse on win AND log return, both periods, >= 4/5 eras, p < .05, >= 4/5 stop-distance buckets)")
late = T.tod >= 840; ok = True; lines = []
for p in ('2018-21', '2022+'):
    g = T[T.per == p]; a, b = st(g[late[g.index]].ret_X1.values, g[late[g.index]].peak_X1.values), st(g[~late[g.index]].ret_X1.values, g[~late[g.index]].peak_X1.values)
    ok &= a['win'] < b['win'] and a['lr'] < b['lr']; lines.append(f"{p}: late {fs(a)} | earlier {fs(b)}")
ne = 0; es = []
for e, g in T.groupby('era', observed=True):
    a, b = st(g[late[g.index]].ret_X1.values, g[late[g.index]].peak_X1.values), st(g[~late[g.index]].ret_X1.values, g[~late[g.index]].peak_X1.values); q = a['win'] < b['win'] and a['lr'] < b['lr']; ne += q
    es.append(f"{e} {a['win']:.0%}/{a['lr']:+.1%} vs {b['win']:.0%}/{b['lr']:+.1%}{'*' if q else ''}")
qb = np.quantile(T.dl_4h.dropna(), [0, .2, .4, .6, .8, 1]); nb = 0
for i in range(5):
    g = T[(T.dl_4h >= qb[i]) & (T.dl_4h <= qb[i + 1])]; a, b = g[late[g.index]], g[~late[g.index]]; nb += (a.ret_X1 > 0).mean() < (b.ret_X1 > 0).mean() and lr(a.ret_X1).mean() < lr(b.ret_X1).mean()
pw = [A71.maxT(v, T.wk.values, late.values[:, None], np.ones((len(T), 1), bool), np.array([-1.0]), nperm=500)[1][0] for v in (T.ret_X1.values.astype(float), (T.ret_X1 > 0).values.astype(float))]
print('    ' + '\n    '.join(lines) + '\n    eras: ' + ' ; '.join(es) + f"\n    stop-distance buckets worse: {nb}/5; permutation p (late worse): return {pw[0]:.3f}, win {pw[1]:.3f} -> {'PASS' if ok and ne >= 4 and nb >= 4 and max(pw) < .05 else 'fail'}")
print("    by entry hour: " + ' ; '.join(f"{hh}:00 win {(g.ret_X1 > 0).mean():.0%} log {lr(g.ret_X1).mean():+.2%} big {(g.ret_X1 <= BIG).mean():.0%} (n {len(g)})" for hh, g in T.groupby(T.tod // 60)))
