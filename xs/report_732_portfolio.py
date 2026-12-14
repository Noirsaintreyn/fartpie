"""Report 732 (declared in IDEOLOGY.md 732): portfolio of the books - correlations, equal-capital and inverse-vol combinations, and slot counts.
Run from the repo root."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut

ERA = (('19-21', ('2019', '2021')), ('22-23', ('2022', '2023')), ('24-26', ('2024', '2026')))

def stats(r, per=252):
    r = np.asarray(r, float); e = np.cumprod(1 + r); y = len(r) / per; return r.mean() / r.std() * np.sqrt(per), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def combine(R, how, per):
    """monthly rebalance; RP weights = inverse trailing vol (63 sessions / 6 months) known at the start of the month"""
    w = pd.DataFrame(1.0, index=R.index, columns=R.columns)
    if how == 'RP':
        vol = R.rolling(63 if per == 252 else 6, min_periods=20 if per == 252 else 4).std().shift(1); iv = 1 / vol
        mon = R.index.to_period('M'); first = ~mon.duplicated(); W = iv[first].reindex(R.index).ffill(); w = W.div(W.sum(axis=1), axis=0).fillna(1 / R.shape[1])
    else: w = w / R.shape[1]
    return (R * w).sum(axis=1)

def boot_p(a, b, per, n=5000):
    idx = a.index; blocks = [np.where(idx.to_period('M') == m)[0] for m in idx.to_period('M').unique()] if per == 252 else [np.array([i]) for i in range(len(a))]
    g = np.random.default_rng(7); A, B = a.values, b.values; out = []
    for _ in range(n):
        ix = np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]); out.append(stats(A[ix], per)[0] > stats(B[ix], per)[0])
    return np.mean(out)

def report(R, per, label):
    print(f"\n=== {label}: {R.index.min():%Y-%m-%d} -> {R.index.max():%Y-%m-%d} ({len(R)} {'days' if per == 252 else 'months'})")
    print('  correlations:\n' + R.corr().round(2).to_string().replace('\n', '\n  '))
    best, bs = None, -9
    for c in R.columns:
        s = stats(R[c], per); print(f"  {c:9s} CAGR {s[1]:+.1%} Sharpe {s[0]:.2f} maxDD {s[2]:.1%} | " + ' '.join(f"{n} {stats(R[c][a:b], per)[1]:+.1%}" for n, (a, b) in ERA if len(R[c][a:b]) > 3))
        if c != 'SPY' and s[0] > bs: best, bs = c, s[0]
    X = R.drop(columns=['SPY'], errors='ignore'); P = {'EW': combine(X, 'EW', per), 'RP': combine(X, 'RP', per)}
    if 'LARGE' in X and 'HIGHPROB' in X: P['RP_LIVE'] = combine(X[['LARGE', 'HIGHPROB']], 'RP', per); P['EW_LIVE'] = combine(X[['LARGE', 'HIGHPROB']], 'EW', per)
    sb = stats(R[best], per)
    for k, s_ in P.items():
        s = stats(s_, per); pb = boot_p(s_, R[best], per); ok = s[0] > sb[0] and s[2] > sb[2] and pb >= .8
        print(f"  {k:8s} CAGR {s[1]:+.1%} Sharpe {s[0]:.2f} maxDD {s[2]:.1%} | " + ' '.join(f"{n} {stats(s_[a:b], per)[1]:+.1%}" for n, (a, b) in ERA if len(s_[a:b]) > 3)
              + f" | vs best single ({best} {sb[0]:.2f} / {sb[2]:.1%}): P(Sharpe better) {pb:.0%} -> {'PASS' if ok else 'fail'}")

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    RAW = pd.read_pickle(SP + 'daily660.pkl')
    # HIGHPROB (715 rebuild), plus slot counts
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    S = L[L.POOL.notna() & L.p80.notna()].copy(); st = S.t.min()
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    B0 = S[(S.POOL >= S.p80) & S.GATE].assign(score=lambda d: d.POOL); idx = C_.index; HP = {}
    for K in (4, 6, 8, 10):
        eq, tk_, _ = book(B0, C_, K, 'score'); HP[K] = eq.pct_change().fillna(0)[idx >= st]
    # LARGE (709 / 713 book), plus slot counts
    from report_707_learner_largecap import COST
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'], D['OP'], D['CL']; SL = T[T.entry >= '2019-08-13']; st2 = SL.entry.min()
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= st2]
    def lbook(K):
        Dd = SL.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; Rr = pd.Series(0.0, index=Dx)
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= K: continue
            op.append(x); e, x = pd.Timestamp(e), pd.Timestamp(x); p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / K, fill_value=0)
        return Rr
    LG = {K: lbook(K) for K in (6, 8, 10, 12)}; print('books built', flush=True)
    # NQ Rule A (unlevered: points / NQ level, NQ level = QQQ x 40.9)
    nq = pd.read_csv('live_data/nq_rule_a_trades.csv', parse_dates=['day']); q = RAW['QQQ'].close.copy(); q.index = naive(q.index)
    nq['lvl'] = q.reindex(nq.day).ffill().values * 40.9; NQA = (nq.groupby('day').net_pts.sum() / nq.groupby('day').lvl.first())
    spy = RAW['SPY'].close.copy(); spy.index = naive(spy.index)
    # (A)/(B) DAILY without MID
    days = LG[6].index; Rd = pd.DataFrame({'LARGE': LG[6], 'HIGHPROB': HP[6].reindex(days).fillna(0), 'NQA': NQA.reindex(days).fillna(0), 'SPY': spy.reindex(days).ffill().pct_change().fillna(0)})
    Rd = Rd[Rd.index <= min(HP[6].index.max(), nq.day.max())]
    report(Rd, 252, 'DAILY: LARGE + HIGHPROB + NQ Rule A')
    # (A)/(B) MONTHLY with MID
    mid = json.load(open('/home/claude/wt_main/live_data/site_series.json'))['mid']; mb = pd.Series(mid['b'], index=pd.PeriodIndex(mid['d'], freq='M')); mr = mb.pct_change()
    Rm = (1 + Rd).groupby(Rd.index.to_period('M')).prod() - 1; Rm['MID'] = mr; Rm = Rm.dropna(); Rm.index = Rm.index.to_timestamp('M')
    report(Rm[['LARGE', 'HIGHPROB', 'MID', 'NQA', 'SPY']], 12, 'MONTHLY: + the website mid-cap book')
    # (C) slots
    print('\n=== (C) slot counts (change only with Sharpe up, DD no worse, eras >= 2/3, P >= 80% vs 6)')
    for nm, Dct in (('HIGHPROB', HP), ('LARGE', LG)):
        base = Dct[6]; sb = stats(base)
        for K, r in Dct.items():
            s = stats(r); ne = sum(stats(r[a:b])[1] >= stats(base[a:b])[1] for _, (a, b) in ERA); pb = boot_p(r, base, 252) if K != 6 else np.nan
            ok = K != 6 and s[0] > sb[0] and s[2] >= sb[2] and ne >= 2 and pb >= .8
            print(f"  {nm:8s} K={K:2d} CAGR {s[1]:+.1%} Sharpe {s[0]:.2f} maxDD {s[2]:.1%} | " + ' '.join(f"{n} {stats(r[a:b])[1]:+.1%}" for n, (a, b) in ERA) + ('' if K == 6 else f" | eras >= {ne}/3, P {pb:.0%} -> {'CHANGE' if ok else 'keep 6'}"))
