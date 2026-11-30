"""Nov 30 2026 (Rey: breakout = close above the previous DAY / WEEK / MONTH high, not an arbitrary N count; volume 1.25x or 1.5x not 2x): report 563 redone with calendar-level breakouts.
Event on day t (fresh): close_t > level_t and close_t-1 <= level_t, level = prior session high (PDH) / prior ISO week high (PWH) / prior calendar month high (PMH); volume_t >= 1.25x or 1.5x 20d median. Enter t+1 open. Exit E10 = first close below prior 10-session low (signal, no time hold) or vector exit EV for flips.
Declared primary (6): PDH/PWH/PMH x {1.25, 1.5} vs all eligible bars, E10, winsorized (small) date-clustered; plus (7) vector bull flips with a vol>=1.5 PDH/PWH/PMH breakout in prior 5 sessions vs without (EV exit). Books: sub-$5 small (484 names, eligibility as 563, 40bp) and 54 large caps (4bp). Bonferroni alpha ~.007 -> admit |t|>=2.7 in test, same sign train, 2022-23, 2024-26."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine; import report_561_anchored_vwap_flips as R
def lvl(q):
    h = q.high; out = {'PDH': h.shift(1)}
    wk = q.index.to_period('W'); mo = q.index.to_period('M')
    out['PWH'] = pd.Series(wk, index=q.index).map(h.groupby(wk).max().shift(1).to_dict()).astype(float)
    out['PMH'] = pd.Series(mo, index=q.index).map(h.groupby(mo).max().shift(1).to_dict()).astype(float)
    # map prior period by period order, not calendar adjacency
    for nm, g in (('PWH', wk), ('PMH', mo)):
        m = h.groupby(g).max(); prev = dict(zip(m.index[1:], m.values[:-1])); out[nm] = pd.Series(g, index=q.index).map(prev).astype(float)
    return out
def book(items, cost, small):
    rows = []
    for tk, q0 in items:
        q = q0[['open', 'high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]
        if len(q) < 300: continue
        reg, _, _, _ = run_state_machine(q.assign(datetime=q.index)); n = len(q); o = q.open.values; c = q.close.values; l = q.low.values; v = q.volume.values
        v20 = pd.Series(v, index=q.index).rolling(20).median().values; vx = v / v20; dv20 = pd.Series(c * v, index=q.index).rolling(20).median().values
        low10 = pd.Series(l, index=q.index).shift(1).rolling(10).min().values; s10 = np.flatnonzero(c < low10); sv = np.flatnonzero(reg != 1); bull = reg == 1; flip = bull & np.r_[False, reg[:-1] != 1]
        pc = np.r_[np.nan, c[:-1]]; trr = np.maximum(q.high.values - q.low.values, np.maximum(abs(q.high.values - pc), abs(q.low.values - pc))); atrp = pd.Series(trr, index=q.index).rolling(14).mean().values / c; ret1 = c / pc - 1
        Ls = lvl(q); ev = {}
        for k, L in Ls.items():
            L = L.values; cr = (c > L) & (np.r_[np.nan, c[:-1]] <= L)
            for th in (1.25, 1.5): ev[f'{k}_{th}'] = cr & (vx >= th)
        any15 = np.zeros(n, bool)
        for k in Ls: any15 |= ev[f'{k}_1.5']
        c5 = pd.Series(any15.astype(float)).rolling(5).max().values > 0
        ok = (np.arange(n) >= 260) & (np.arange(n) < n - 2) & ((c < 5) & (dv20 >= 5e5) if small else np.ones(n, bool))
        for t in np.flatnonzero(ok):
            i = np.searchsorted(s10, t + 1); e10 = s10[i] + 1 if i < len(s10) and s10[i] + 1 < n else np.nan
            r10 = o[int(e10)] / o[t + 1] - 1 - cost if e10 == e10 else np.nan; rv = np.nan
            if bull[t]:
                j = np.searchsorted(sv, t + 1)
                if j < len(sv) and sv[j] + 1 < n: rv = o[sv[j] + 1] / o[t + 1] - 1 - cost
            rows.append((tk, q.index[t], r10, rv, bool(flip[t]), bool(c5[t]), bool(bull[t]), float(vx[t]), float(atrp[t]), float(ret1[t]), *[bool(ev[k][t]) for k in ev]))
    D = pd.DataFrame(rows, columns=['tk', 'd', 'r10', 'rv', 'flip', 'c5', 'bull', 'vx', 'atrp', 'ret1'] + list(ev)); D['era'] = R.eraof(D.d); D['day'] = D.d; return D, list(ev)
def win(s, small): 
    if not small: return s
    lo, hi = s.quantile([.05, .95]); return s.clip(lo, hi)
def cmp(D, base, ev, y, nm, small, store):
    out = f'{nm:<18}'; res = {}
    for per, sel in (('train', D.era == '2019-21'), ('test', D.era != '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        b = base & sel & D[y].notna(); e = ev & sel & D[y].notna()
        if e.sum() < 20: out += f'| {per}: n={e.sum()} '; res[per] = None; continue
        g = D[b | e]; yy = win(g[y], small); X = sm.add_constant(e[b | e].astype(float)); f = sm.OLS(yy, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.d)[0]})
        res[per] = (f.params.iloc[1], f.tvalues.iloc[1]); out += f'| {per}: n{int(e.sum()):5d} ev {yy[e[b | e]].mean() * 100:+6.2f}% base {yy[~e[b | e]].mean() * 100:+6.2f}% d {f.params.iloc[1] * 100:+6.2f} t{f.tvalues.iloc[1]:+5.1f} med {g[y][e[b | e]].median() * 100:+5.1f}% '
    print(out); store.append((nm, res))
def run(name, items, cost, small):
    D, evs = book(items, cost, small); print(f'\n===== {name}: bars {len(D)}, names {D.tk.nunique()}, flips {int(D.flip.sum())}'); st = []; allb = D.r10.notna()
    print('-- breakout vs all eligible bars, E10 exit')
    for k in evs: cmp(D, allb & ~D[k], D[k], 'r10', k, small, st)
    print('-- (7) vector bull flips with vol>=1.5 calendar-level breakout in prior 5 sessions vs without (EV exit / E10)')
    fl = D.flip & D.rv.notna(); cmp(D, fl & ~D.c5, fl & D.c5, 'rv', 'flip+brk5d EV', small, st); fl2 = D.flip & D.r10.notna(); cmp(D, fl2 & ~D.c5, fl2 & D.c5, 'r10', 'flip+brk5d E10', small, st)
    for nm, res in st:
        te, tr, a, b = (res.get(k) for k in ('test', 'train', '2022-23', '2024-26'))
        if te is None: continue
        sg = lambda x: np.sign(x[0]); ok = abs(te[1]) >= 2.7 and tr and sg(tr) == sg(te) and a and sg(a) == sg(te) and b and sg(b) == sg(te)
        if ok or abs(te[1]) >= 2.0: print(f'   >> {nm}: test t {te[1]:+.1f} {"ADMIT" if ok else "(|t|>=2, not admitted)"}')
if __name__ == '__main__':
    W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb')); W2 = [(tk, q) for tk, q in W.items()]
    run('SMALL sub-$5', W2, 0.004, True)
    import glob, os
    big = [(os.path.basename(p)[:-8], R.daily_large(os.path.basename(p)[:-8])) for p in sorted(glob.glob('data/yahoo/daily_v/*.parquet'))]
    run('LARGE 54', [(a, b) for a, b in big if b is not None], 0.0004, False)
