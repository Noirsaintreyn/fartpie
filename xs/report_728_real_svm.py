"""Report 728 (declared in IDEOLOGY.md 728): a full-history, tuned, class-balanced SVM on winning vs losing trades. U1 = high-prob daily flips, U2 = live large-cap screener.
Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score

GRID = [('linear', c, 'scale') for c in (0.01, 0.1, 1, 10)] + [('rbf', c, g) for c in (0.1, 1, 10) for g in ('scale', 0.01, 0.1)]

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def boot(Rm, n=5000):
    mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    return pd.DataFrame([[mstats(A[ix, j])[0] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(n))], columns=Rm.columns)

def svm(k, c, g): return SVC(kernel=k, C=c, gamma=g, class_weight='balanced', cache_size=2000, max_iter=200000)

def fit_score(Tr, Te, feats, lab, k, c, g):
    m_, s_ = Tr[feats].mean(), Tr[feats].std().replace(0, 1).fillna(1); return svm(k, c, g).fit((Tr[feats] - m_) / s_, Tr[lab]).decision_function((Te[feats] - m_) / s_)

def tune(Tr, feats, lab):
    best, rows = None, []
    for k, c, g in GRID:
        aucs = []
        for y in (2019, 2020, 2021):
            a, b = Tr[Tr.y_ != y], Tr[Tr.y_ == y]
            if b[lab].nunique() == 2: aucs.append(roc_auc_score(b[lab], fit_score(a, b, feats, lab, k, c, g)))
        rows.append((k, c, g, np.mean(aucs)))
        if best is None or np.mean(aucs) > best[3]: best = (k, c, g, np.mean(aucs))
    return best, rows

def prate(L, tcol):
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for ix in L.sort_values(tcol).index:
        e = L.at[ix, tcol]
        while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3; tk = L.at[ix, 'tk']; pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    return pd.Series(pr)

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    # ---------------- U1 high-prob
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit); L['y_'] = L.t.dt.year
    L['PRATE'] = prate(L, 't'); F = FW + ['PRATE']; tr = L.y_.between(2019, 2021) & (L.exit < '2022-01-01'); L['RUN'] = (L.net >= L[tr].net.quantile(.9)).astype(int)
    for lab in ('y', 'RUN'):
        bst, rows = tune(L[tr], F, lab); print(f"728 U1 tuning ({'WIN' if lab == 'y' else 'RUNNER'} label), leave-one-year-out AUC in 2019-21: best {bst[0]} C {bst[1]} gamma {bst[2]} AUC {bst[3]:.3f} | " + ' '.join(f"{k[:3]}/{c}/{g}:{a:.3f}" for k, c, g, a in rows), flush=True)
        L['SVM_FROZEN' if lab == 'y' else 'SVM_RUN'] = fit_score(L[tr], L, F, lab, *bst[:3])
        if lab == 'y': BEST = bst
    L['SVM_EXPAND'] = np.nan
    for yr in range(2020, 2027):
        a = L[L.exit < f'{yr}-01-01']; cur = L.y_ == yr
        if cur.any(): L.loc[cur, 'SVM_EXPAND'] = fit_score(a, L[cur], F, 'y', *BEST[:3])
    L['POOL'] = online(L, 't', F); print('scored', flush=True)
    M = ['POOL', 'SVM_FROZEN', 'SVM_EXPAND', 'SVM_RUN']
    for c in M: L[c + '_c'] = trailing_cut(L.t.values, L[c].values, 365, .8)
    print('\nU1 test AUC (win) by era / top-20% mean net by era:')
    for c in M:
        z = L[L[c].notna()]; au = [roc_auc_score(z[z.y_.between(a, b)].y, z[z.y_.between(a, b)][c]) if z.y_.between(a, b).sum() > 50 else np.nan for _, (a, b) in ERA]
        top = z[c] >= z[c + '_c']; print(f"  {c:10s} AUC " + ' / '.join(f"{v:.3f}" for v in au) + ' | top-20% ' + ' / '.join(f"{z[top & z.y_.between(a, b)].net.mean():+.1%}" for _, (a, b) in ERA))
    RAW = pd.read_pickle(SP + 'daily660.pkl'); C_ = pd.concat({t: RAW[t].close for t in sorted(set(L.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); L['GATE'] = [bool(vrel.get(t, False)) for t in L.t]; idx = C_.index
    for lab, cands, yrs in (('FROZEN (test years 2018 + 2022-26)', ('SVM_FROZEN', 'SVM_RUN'), lambda y: (y == 2018) | (y >= 2022)), ('EXPAND (2020-26)', ('SVM_EXPAND',), lambda y: y >= 2020)):
        S = L[yrs(L.y_) & L[['POOL', 'POOL_c'] + [x for c in cands for x in (c, c + '_c')]].notna().all(axis=1)]; st = S.t.min(); R, Bk = {}, {}
        print(f"\nU1 book, {lab}: 6 slots, VIX gate, top 20% of each score")
        for c in ('POOL',) + cands:
            D = S[(S[c] >= S[c + '_c']) & S.GATE].assign(score=lambda d, c=c: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); f = metrics(eq, idx >= st); R[c] = eq.pct_change().fillna(0)[idx >= st]
            ev_ = {n: metrics(eq, (idx >= f'{a}-01-01') & (idx <= f'{b}-12-31') & (idx >= st))['CAGR'] for n, (a, b) in ERA if yrs(pd.Series([a])).iloc[0]}; Bk[c] = (f, ev_)
            print(f"  {c:10s} trades {len(tk_)} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v:+.1%}" for k, v in ev_.items()))
        O = boot(pd.DataFrame(R)); b = Bk['POOL']
        for c in cands:
            x = Bk[c]; ne = sum(x[1][e] >= b[1][e] for e in x[1]); pb = np.mean(O[c] > O.POOL); ok = x[0]['Sharpe'] > b[0]['Sharpe'] and x[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8
            print(f"  {c} vs POOL: Sharpe {x[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {x[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/{len(x[1])}, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep POOL'}")
    # ---------------- U2 live large-cap screener
    from report_707_learner_largecap import N, COST
    D2 = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL, FEATS = D2['T'].copy(), D2['OP'], D2['CL'], D2['FEATS']; T['y_'] = T.entry.dt.year; F2 = FEATS + ['PRATE']
    tr2 = T.y_.between(2019, 2021) & (T.exit < '2022-01-01'); bst2, rows2 = tune(T[tr2], F2, 'y')
    print(f"\n728 U2 tuning (WIN), leave-one-year-out AUC in 2019-21: best {bst2[0]} C {bst2[1]} gamma {bst2[2]} AUC {bst2[3]:.3f}", flush=True)
    T['SVM'] = fit_score(T[tr2], T, F2, 'y', *bst2[:3]); T = T.sort_values('entry').reset_index(drop=True); tt = T.entry.values; v = T.SVM.values; p50 = np.full(len(T), np.nan); dd = T.entry.dt.normalize().values
    for d in np.unique(dd):
        a, b_ = np.searchsorted(tt, d - np.timedelta64(90, 'D')), np.searchsorted(tt, d); w = v[a:b_]
        if len(w) >= 100: p50[dd == d] = np.quantile(w, .5)
    T['SVM_m'] = p50; S = T[(T.y_ >= 2022) & T.SVM_m.notna()].copy(); st = S.entry.min()
    print('  U2 test AUC 22-23 / 24-26: ' + ' / '.join(f"{roc_auc_score(S[S.y_.between(a, b)].y, S[S.y_.between(a, b)].SVM):.3f}" for a, b in ((2022, 2023), (2024, 2026))))
    def taken(Dd, key):
        Dd = Dd.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= st]
    def bk(TK):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    RA = {nm: bk(taken(Dd, 'RATIO')) for nm, Dd in (('LIVE', S), ('SVM_FILTER', S[S.SVM >= S.SVM_m]))}
    for nm, s in RA.items():
        c_ = mstats(s.values); print(f"  {nm:10s} CAGR {c_[1]:+.1%} Sharpe {c_[0]:.2f} maxDD {c_[2]:.1%} | " + ' '.join(f"{n} {mstats(s[a:b_].values)[1]:+.1%}" for n, (a, b_) in (('22-23', ('2022', '2023')), ('24-26', ('2024', '2026')))))
    O = boot(pd.DataFrame(RA)); x, b = mstats(RA['SVM_FILTER'].values), mstats(RA['LIVE'].values); pb = np.mean(O.SVM_FILTER > O.LIVE)
    ne = sum(mstats(RA['SVM_FILTER'][a:b_].values)[1] >= mstats(RA['LIVE'][a:b_].values)[1] for a, b_ in (('2022', '2023'), ('2024', '2026')))
    print(f"  SVM_FILTER vs LIVE: Sharpe {x[0]:.2f} vs {b[0]:.2f}, maxDD {x[2]:.1%} vs {b[2]:.1%}, eras >= {ne}/2, P(better) {pb:.0%} -> {'REPLACE' if x[0] > b[0] and x[2] >= b[2] and ne >= 2 and pb >= .8 else 'keep LIVE'}")
