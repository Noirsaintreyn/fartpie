"""Report 725b (declared in IDEOLOGY.md 725b): book stage for the 725 jump-screen leads. U1 = the high-prob book with vol / jump-beta cuts; U3 = raw 54-name
intraday, continuous vol alone vs vol + jump beta + intraday jump share. Run from the repo root (needs the u725_*.pkl files from report 725)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from report_718_intraday_learner import mstats as m718, day_cut, book as book718

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def boot(Rm, n=5000):
    mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    return pd.DataFrame([[mstats(A[ix, j])[0] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(n))], columns=Rm.columns)

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    # ---------------- U1: the high-prob book
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    F1 = pd.read_pickle(SP + 'u725_U1.pkl')[['tk', 't', 'BV22', 'JBETA']]; L = L.merge(F1, on=['tk', 't'], how='left')
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    tr = L.t.dt.year.between(2019, 2021); bv = L[tr].BV22.quantile([1 / 3, 2 / 3]).values; jb = L[tr].JBETA.quantile(2 / 3)
    S = L[L.POOL.notna() & L.p80.notna()].copy(); st = S.t.min(); RAW = pd.read_pickle(SP + 'daily660.pkl')
    C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    B0 = S[(S.POOL >= S.p80) & S.GATE]; idx = C_.index; eras = {'19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
    V = {'POOL': B0.assign(score=B0.POOL), 'V1_BVTOP': B0[B0.BV22 >= bv[1]].assign(score=lambda d: d.POOL), 'V2_DROPLOWBV': B0[B0.BV22 > bv[0]].assign(score=lambda d: d.POOL),
         'V3_JBTOP': B0[B0.JBETA >= jb].assign(score=lambda d: d.POOL), 'V4_ORDER_BV': B0.assign(score=B0.BV22.fillna(-1))}
    print(f"725b U1 high-prob book from {st:%Y-%m-%d}: {len(B0)} candidates; BV22 tercile cuts (2019-21) {bv.round(3)}, JBETA top-tercile cut {jb:.2f}"); Bk, R = {}, {}
    for nm, D in V.items():
        eq, tk_, _ = book(D, C_, 6, 'score'); f = metrics(eq, idx >= st); ev_ = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}; Bk[nm] = (f, ev_); R[nm] = eq.pct_change().fillna(0)[idx >= st]
        print(f"  {nm:13s} candidates {len(D):4d} trades {len(tk_):3d} win {np.mean(tk_ > 0):.0%} avg {np.mean(tk_):+.1%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v:+.1%}" for k, v in ev_.items()))
    O = boot(pd.DataFrame(R)); b = Bk['POOL']
    for nm in list(V)[1:]:
        x = Bk[nm]; ne = sum(x[1][e] >= b[1][e] for e in eras); pb = np.mean(O[nm] > O.POOL); ok = x[0]['Sharpe'] > b[0]['Sharpe'] and x[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8
        print(f"  {nm} vs POOL: Sharpe {x[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {x[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep POOL'}")
    # ---------------- U3: raw 54-name intraday, vol alone vs vol + jump beta + jump share
    U = pd.read_pickle(SP + 'u725_U3.pkl'); X = pd.read_pickle(SP + 'a720.pkl')[['tk', 'tf', 't', 'exit']].rename(columns={'tf': 'grp'}); U = U.merge(X, on=['tk', 'grp', 't'], how='left')
    print('\n725b U3 raw 54-name intraday (test years 2018 + 2022-26): COMBO (vol + jump beta + jump share) vs BV_TOP (continuous vol alone)')
    for tf in ('15m', '1h', '4h'):
        T = U[(U.grp == tf) & U[['BV22', 'JBETA', 'RJ32']].notna().all(axis=1)].sort_values('t').reset_index(drop=True); cd = 365 if tf == '4h' else 90
        for f in ('BV22', 'JBETA', 'RJ32'):                                                          # prior-window percentile rank (no look-ahead)
            d = T.t.dt.normalize().values; v = T[f].values; out = np.full(len(T), np.nan)
            for x in np.unique(d):
                a, b_ = np.searchsorted(d, x - np.timedelta64(cd, 'D')), np.searchsorted(d, x); w = np.sort(v[a:b_]); cur = d == x
                if len(w) >= 100: out[cur] = np.searchsorted(w, v[cur]) / len(w)
            T['P_' + f] = out
        T['COMBO'] = T[['P_BV22', 'P_JBETA', 'P_RJ32']].mean(axis=1); T['BVS'] = T.BV22
        for c in ('COMBO', 'BVS'): T[c + '_c'] = day_cut(T, c, days=cd)
        S3 = T[T.COMBO.notna() & T.COMBO_c.notna() & T.BVS_c.notna() & ~T.y_.between(2019, 2021)].copy(); bd = pd.bdate_range(S3.t.min().normalize(), S3.exit.max().normalize()); RR = {}
        for c in ('BVS', 'COMBO'):
            r, n = book718(S3[S3[c] >= S3[c + '_c']], c, bd); RR[c] = r; cs = m718(r.values)
            print(f"  {tf} {('BV_TOP' if c == 'BVS' else 'COMBO'):6s} trades {n} | CAGR {cs[1]:+.1%} Sharpe {cs[0]:.2f} maxDD {cs[2]:.1%} | runner-tercile share: top20 mean net {S3[S3[c] >= S3[c + '_c']].net.mean():+.2%}")
        O3 = boot(pd.DataFrame(RR), 3000); pb = np.mean(O3.COMBO > O3.BVS)
        print(f"  {tf} P(COMBO Sharpe > BV_TOP) {pb:.0%} -> {'jump beta / jump share ADD to vol' if pb >= .8 else 'no add over continuous vol'}")
