"""Report 721 (declared in IDEOLOGY.md 721): realised-vol preference inside the LIVE large-cap screener book. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST, clean
from report_718_intraday_learner import day_cut

ERA = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))

if __name__ == '__main__':
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL = D['T'].copy(), D['OP'], D['CL']; RAW = pd.read_pickle(SP + 'daily660.pkl'); rv = {}
    for tk in T.tk.unique():
        q = clean(RAW[tk]); r = np.log(q.close).diff(); rv[tk] = np.sqrt((r ** 2).rolling(22).mean() * 252)
    T['RV22'] = [rv[tk].iloc[rv[tk].index.searchsorted(e.normalize()) - 1] for tk, e in zip(T.tk, T.entry)]
    T['t'] = T.entry
    Ts = T.sort_values('t').reset_index(drop=True); Ts['RV_50'] = day_cut(Ts, 'RV22', q=.5); Ts['RV_80'] = day_cut(Ts, 'RV22', q=.8)
    S = Ts[(Ts.entry >= '2019-08-13') & Ts.RV22.notna() & Ts.RV_80.notna()].copy(); st = S.entry.min()
    print(f"721: {len(S)} live-screener candidates ({S.tk.nunique()} names) from {st:%Y-%m-%d}; RV22 median {S.RV22.median():.0%}; corr(RV22, ratio) {S.RV22.corr(S.RATIO, method='spearman'):+.2f}")
    def taken(Dd, key):
        Dd = Dd.sort_values(['entry', key, 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; out = []
        for e, x, r, tk in zip(Dd.entry.values, Dd.exit.values, Dd.ret.values, Dd.tk.values):
            op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(x); out.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
        return out
    allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= st]
    def book(TK):
        Rr = pd.Series(0.0, index=Dx)
        for tk, e, x, r in TK:
            p0, p1 = OP[tk].get(e), OP[tk].get(x)
            if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
            d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
            path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
            rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
            Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0)
        return Rr
    def stats(s):
        s = np.asarray(s); e = np.cumprod(1 + s); y = len(s) / 252; return e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min(), s.mean() / s.std() * 252 ** .5
    V = {'LIVE': (S, 'RATIO'), 'ORD_RV': (S, 'RV22'), 'ORD_ATRP': (S, 'ATRP15'), 'TOP50_RV': (S[S.RV22 >= S.RV_50], 'RATIO'), 'TOP20_RV': (S[S.RV22 >= S.RV_80], 'RATIO')}; R = {}
    print(f'\nBook: 6 slots, 2bp, daily MTM, from {st:%Y-%m-%d}')
    for nm, (Dd, key) in V.items():
        TK = taken(Dd, key); s = book(TK); R[nm] = s; c_, dd, sh = stats(s.values)
        print(f"  {nm:9s} trades {len(TK):5d} win {np.mean([t[3] > 0 for t in TK]):.0%} avg {np.mean([t[3] for t in TK]):+.2%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA))
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    O = pd.DataFrame([[stats(A[ix, j])[2] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(5000))], columns=Rm.columns)
    b = stats(R['LIVE'].values)
    for nm in list(V)[1:]:
        s = R[nm]; cs = stats(s.values); ne = sum(stats(s[str(a):str(bb)].values)[0] >= stats(R['LIVE'][str(a):str(bb)].values)[0] for _, (a, bb) in ERA); pb = np.mean(O[nm] > O.LIVE)
        ok = cs[2] > b[2] and cs[1] >= b[1] and ne >= 2 and pb >= .8
        print(f"  {nm} vs LIVE: Sharpe {cs[2]:.2f} vs {b[2]:.2f}, maxDD {cs[1]:.1%} vs {b[1]:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep LIVE'}")
