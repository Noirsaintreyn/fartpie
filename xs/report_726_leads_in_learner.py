"""Report 726 (declared in IDEOLOGY.md 726): the 725 jump-screen leads as inputs to the 300-flip look-back learner. B = high-prob (POOL), A = large-cap learner.
Run from the repo root (needs u725_U1.pkl / u725_U2.pkl from report 725 and t713A.pkl from report 713)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut

LEADS = ['BV22', 'C5', 'JBETA', 'DBETA', 'VTS']

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def boot(Rm, n=5000):
    mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    return pd.DataFrame([[mstats(A[ix, j])[0] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(n))], columns=Rm.columns)

def fill(D, cols):
    X = D[cols].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); D[cols] = X.fillna(X.median()); return D

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    # ---------------- B: high-prob
    if not __import__('os').getenv('ONLY_A'):
        L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
        L = L.merge(pd.read_pickle(SP + 'u725_U1.pkl')[['tk', 't'] + LEADS], on=['tk', 't'], how='left'); L = fill(L, LEADS)
        ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
        for d, g in L.groupby('t'):
            while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
            b = gw / gn if gn else 0.3
            for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
        L['PRATE'] = pd.Series(pr); PF = FW + ['PRATE']
        L['POOL'] = online(L, 't', PF); L['POOL_L'] = online(L, 't', PF + LEADS)
        for c in ('POOL', 'POOL_L'): L[c + '_c'] = trailing_cut(L.t.values, L[c].values, 365, .8)
        S = L[L[['POOL', 'POOL_L', 'POOL_c', 'POOL_L_c']].notna().all(axis=1)].copy(); st = S.t.min(); RAW = pd.read_pickle(SP + 'daily660.pkl')
        C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
        vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
        idx = C_.index; eras = {'19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}; Bk, R = {}, {}
        print(f"726 B high-prob from {st:%Y-%m-%d}")
        for c in ('POOL', 'POOL_L'):
            D = S[(S[c] >= S[c + '_c']) & S.GATE].assign(score=lambda d, c=c: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); f = metrics(eq, idx >= st)
            ev_ = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}; Bk[c] = (f, ev_); R[c] = eq.pct_change().fillna(0)[idx >= st]
            print(f"  {c:7s} trades {len(tk_)} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v:+.1%}" for k, v in ev_.items()))
        O = boot(pd.DataFrame(R)); b, x = Bk['POOL'], Bk['POOL_L']; ne = sum(x[1][e] >= b[1][e] for e in eras); pb = np.mean(O.POOL_L > O.POOL)
        print(f"  POOL+LEADS vs POOL: Sharpe {x[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {x[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> "
              + ('REPLACE' if x[0]['Sharpe'] > b[0]['Sharpe'] and x[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8 else 'keep POOL'))
    # ---------------- A: large-cap learner
    from report_707_learner_largecap import N, COST          # VTS is already in the 713 cache (same definition), so only the missing LEADS are merged
    D = pd.read_pickle(SP + 't713A.pkl'); T, OP, CL, FEATS = D['T'].copy(), D['OP'], D['CL'], D['FEATS']; LA = LEADS + ['RJ32']
    U2 = pd.read_pickle(SP + 'u725_U2.pkl')[['tk', 't'] + [c for c in LA if c not in T.columns]].rename(columns={'t': 'entry'}); T = T.merge(U2.drop_duplicates(['tk', 'entry']), on=['tk', 'entry'], how='left'); T = fill(T, LA)
    T['S_BASE'] = online(T, 'entry', FEATS + ['PRATE']); T['S_LEADS'] = online(T, 'entry', FEATS + ['PRATE'] + LA)
    T = T.sort_values('entry').reset_index(drop=True); tt = T.entry.values
    for c in ('S_BASE', 'S_LEADS'):
        v = T[c].values; p50 = np.full(len(T), np.nan); dd = T.entry.dt.normalize().values
        for d in np.unique(dd):
            a, b_ = np.searchsorted(tt, d - np.timedelta64(90, 'D')), np.searchsorted(tt, d); w = v[a:b_]; w = w[~np.isnan(w)]
            if len(w) >= 100: p50[dd == d] = np.quantile(w, .5)
        T[c + '_m'] = p50
    S = T[T[['S_BASE', 'S_LEADS', 'S_BASE_m', 'S_LEADS_m']].notna().all(axis=1) & (T.entry >= '2019-08-13')].copy(); st = S.entry.min()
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
    V = {'LIVE': (S, 'RATIO'), 'BASE_FILTER': (S[S.S_BASE >= S.S_BASE_m], 'RATIO'), 'LEADS_FILTER': (S[S.S_LEADS >= S.S_LEADS_m], 'RATIO'), 'BASE_RANK': (S, 'S_BASE'), 'LEADS_RANK': (S, 'S_LEADS')}; RA = {}
    print(f"\n726 A large-cap learner from {st:%Y-%m-%d} ({len(S)} candidates)")
    for nm, (Dd, key) in V.items():
        TK = taken(Dd, key); s = bk(TK); RA[nm] = s; c_ = mstats(s.values)
        print(f"  {nm:12s} trades {len(TK)} | CAGR {c_[1]:+.1%} Sharpe {c_[0]:.2f} maxDD {c_[2]:.1%} | " + ' '.join(f"{n} {mstats(s[a:b_].values)[1]:+.1%}" for n, (a, b_) in (('19-21', ('2019', '2021')), ('22-23', ('2022', '2023')), ('24-26', ('2024', '2026')))))
    O = boot(pd.DataFrame(RA))
    for use in ('FILTER', 'RANK'):
        b, x = RA[f'BASE_{use}'], RA[f'LEADS_{use}']; cb, cx = mstats(b.values), mstats(x.values)
        ne = sum(mstats(x[a:b_].values)[1] >= mstats(b[a:b_].values)[1] for a, b_ in (('2019', '2021'), ('2022', '2023'), ('2024', '2026'))); pb = np.mean(O[f'LEADS_{use}'] > O[f'BASE_{use}'])
        print(f"  LEADS_{use} vs BASE_{use}: Sharpe {cx[0]:.2f} vs {cb[0]:.2f}, maxDD {cx[2]:.1%} vs {cb[2]:.1%}, eras >= {ne}/3, P(better) {pb:.0%}, P(beats LIVE) {np.mean(O[f'LEADS_{use}'] > O.LIVE):.0%} -> "
              + ('REPLACE' if cx[0] > cb[0] and cx[2] >= cb[2] and ne >= 2 and pb >= .8 else 'keep base'))
