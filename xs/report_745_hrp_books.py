"""Report 745 (IDEOLOGY 745): Hierarchical Risk Parity across the books (LARGE, HIGHPROB, SUB5, NQ Rule A) vs EW / RP / EW_LIVE."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from report_740_afml_lc import verdict, mstats, ec, E3
from vector_pine import run_state_machine

def hrp_w(R):
    cov, corr = R.cov().values, R.corr().fillna(0).values; d = np.sqrt(np.clip((1 - corr) / 2, 0, None)); np.fill_diagonal(d, 0)
    order = list(leaves_list(linkage(squareform(d, checks=False), 'single'))); w = pd.Series(1.0, index=order)
    def cvar(ix): c = cov[np.ix_(ix, ix)]; iv = 1 / np.diag(c); iv /= iv.sum(); return iv @ c @ iv
    clusters = [order]
    while clusters:
        clusters = [c[j:k] for c in clusters for j, k in ((0, len(c) // 2), (len(c) // 2, len(c))) if len(c) > 1]
        for i in range(0, len(clusters), 2):
            a, b = clusters[i], clusters[i + 1]; va, vb = cvar(a), cvar(b); al = 1 - va / (va + vb); w[a] *= al; w[b] *= 1 - al
    out = np.zeros(R.shape[1]); out[w.index.values] = w.values; return out / out.sum()

def combine(R, how):
    mon = R.index.to_period('M'); first = np.where(~mon.duplicated())[0]; W = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    for i in first:
        hist = R.iloc[max(0, i - 252):i]
        if how == 'EW' or len(hist) < 126: w = np.ones(R.shape[1]) / R.shape[1]
        elif how == 'RP': iv = 1 / hist.iloc[-63:].std().replace(0, np.nan).fillna(hist.std().max()).values; w = iv / iv.sum()
        else: w = hrp_w(hist)
        W.iloc[i] = w
    W = W.ffill(); return (R * W).sum(axis=1), W

if __name__ == '__main__':
    from report_697_highprob_book import book, COST as HCOST
    from report_705_online_learner import FW
    from report_707_learner_largecap import COST
    RAW = pd.read_pickle(SP + 'daily660.pkl')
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
    eq, _, _ = book(S[(S.POOL >= S.p80) & S.GATE].assign(score=lambda d: d.POOL), C_, 6, 'score'); HP = eq.pct_change().fillna(0)[C_.index >= st]
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'], D['OP'], D['CL']; SL = T[T.entry >= '2019-08-13']; allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= SL.entry.min()]
    Dd = SL.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; LG = pd.Series(0.0, index=Dx)
    for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
        op = [o for o in op if o > e]
        if len(op) >= 6: continue
        op.append(x); e, x = pd.Timestamp(e), pd.Timestamp(x); p0, p1 = OP[tk].get(e), OP[tk].get(x)
        if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
        d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
        path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
        rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1); LG = LG.add(rr.reindex(Dx).fillna(0) / 6, fill_value=0)
    nq = pd.read_csv('live_data/nq_rule_a_trades.csv', parse_dates=['day']); q = RAW['QQQ'].close.copy(); q.index = naive(q.index)
    nq['lvl'] = q.reindex(nq.day).ffill().values * 40.9; NQA = nq.groupby('day').net_pts.sum() / nq.groupby('day').lvl.first()
    F = pd.read_csv('/home/claude/wt_main/flip_history.csv', parse_dates=['d']); F = F[F.tk.isin(set(RAW))].copy(); ex = {}
    for tk, g in F.groupby('tk'):
        q5 = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q5.index = naive(q5.index); q5 = q5[~q5.index.duplicated()].sort_index()
        reg = np.asarray(run_state_machine(q5[['open', 'high', 'low', 'close']].assign(datetime=q5.index))[0]); di = q5.index
        for ix, d in zip(g.index, g.d):
            k = di.searchsorted(d)
            if k >= len(di) or di[k] != d: continue
            nb = np.where(reg[k + 1:] != 1)[0]
            if len(nb): ex[ix] = di[k + 1 + nb[0]]
    F['exit'] = pd.Series(ex); F = F[F.exit.notna()].sort_values('d'); lo, hi = F.r.quantile([.01, .99]); F['rw'] = F.r.clip(lo, hi); op = []; pn = []
    for d, x, r in zip(F.d, F.exit, F.rw):
        op = [o for o in op if o > d]
        if len(op) >= 8: continue
        op.append(x); pn.append((x, np.log1p(r / 8)))
    s5 = pd.Series([v for _, v in pn], index=pd.DatetimeIndex([t for t, _ in pn])).groupby(level=0).sum(); SUB5 = np.expm1(s5.reindex(pd.bdate_range(F.d.min(), F.exit.max()), fill_value=0.0))
    days = LG.index; R = pd.DataFrame({'LARGE': LG, 'HIGHPROB': HP.reindex(days).fillna(0), 'SUB5': SUB5.reindex(days).fillna(0), 'NQA': NQA.reindex(days).fillna(0)})
    end = min(HP.index.max(), nq.day.max(), SUB5.index.max(), LG.index.max()); R = R[(R.index >= max(SUB5.index.min(), days.min())) & (R.index <= end)]
    print(f"745: {R.index.min():%Y-%m-%d} -> {R.index.max():%Y-%m-%d} ({len(R)} days)\n  correlations:\n  " + R.corr().round(2).to_string().replace('\n', '\n  '))
    for c in R: s = mstats(R[c]); print(f"  {c:8s} CAGR {s[1]:+.1%} Sharpe {s[0]:.2f} maxDD {s[2]:.1%} | " + ' '.join(f"{e} {ec(R[c], a, b):+.1%}" for e, (a, b) in E3))
    P = {}; Wd = {}
    for how in ('EW', 'RP', 'HRP'): P[how], Wd[how] = combine(R, how)
    P['EW_LIVE'], _ = combine(R[['LARGE', 'HIGHPROB']], 'EW')
    for k, s_ in P.items(): s = mstats(s_); print(f"  {k:8s} CAGR {s[1]:+.1%} Sharpe {s[0]:.2f} maxDD {s[2]:.1%} | " + ' '.join(f"{e} {ec(s_, a, b):+.1%}" for e, (a, b) in E3))
    print('  mean HRP weights: ' + ', '.join(f"{c} {w:.0%}" for c, w in Wd['HRP'].mean().items()) + ' | RP: ' + ', '.join(f"{c} {w:.0%}" for c, w in Wd['RP'].mean().items()))
    bd = R.index
    for k in ('HRP', 'RP'):
        for b in ('EW', 'EW_LIVE'):
            ok, ne, p = verdict(P[k], P[b], bd); print(f"  {k} vs {b}: Sharpe {mstats(P[k])[0]:.2f} vs {mstats(P[b])[0]:.2f}, DD {mstats(P[k])[2]:.1%} vs {mstats(P[b])[2]:.1%}, eras {ne}/3, P {p:.0%} -> {'PASS' if ok else 'fail'}{'' if (k, b) == ('HRP', 'EW') else ' (reported)'}")
    pd.to_pickle(pd.DataFrame(P), SP + 'r745.pkl'); R.to_pickle(SP + 'r745_books.pkl')
