"""Report 716b (declared in IDEOLOGY.md 716b): model-free baselines. B: does the high-prob selector beat random picks among VIX-gate-open flips?
A: month-block resample of the large-cap screener's A2_SKIP vs LIVE. Run from the repo root: python3 xs/report_716b_random.py"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut

def mstats(r):
    e = (1 + r).cumprod(); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

def boot(Rm, n=5000, seed=7):
    mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; rng = np.random.default_rng(seed); A = Rm.values; out = []
    for _ in range(n):
        ix = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))]); out.append([v for j in range(A.shape[1]) for v in mstats(A[ix, j])])
    return pd.DataFrame(out, columns=[f'{c}_{k}' for c in Rm.columns for k in ('SH', 'CAGR', 'DD')])

if __name__ == '__main__':
    # ---------------- A: large-cap screener, A2_SKIP vs LIVE
    X = pd.read_parquet(SP + 'site709_daily.parquet')[['LIVE', 'A2_SKIP']]; O = boot(X)
    eras = {'19-21': ('2019', '2021'), '22-23': ('2022', '2023'), '24-26': ('2024', '2026')}; ne = 0; parts = []
    for k, (a, b) in eras.items():
        s = X[a:b]; ca, cl = mstats(s.A2_SKIP.values)[1], mstats(s.LIVE.values)[1]; ne += ca >= cl; parts.append(f"{k} {ca:+.1%} vs {cl:+.1%}")
    pb = np.mean(O.A2_SKIP_SH > O.LIVE_SH); pd_ = np.mean(O.A2_SKIP_DD > O.LIVE_DD); d = O.A2_SKIP_SH - O.LIVE_SH
    print(f"716b A large-cap screener, A2_SKIP vs LIVE ({X.index.min():%Y-%m} -> {X.index.max():%Y-%m}): full Sharpe {mstats(X.A2_SKIP.values)[0]:.2f} vs {mstats(X.LIVE.values)[0]:.2f}")
    print(f"  bootstrap Sharpe difference median {d.median():+.2f}, 90% [{d.quantile(.05):+.2f}, {d.quantile(.95):+.2f}], P(A2_SKIP better) {pb:.0%}, P(shallower max DD) {pd_:.0%}")
    print(f"  eras CAGR: {' | '.join(parts)} -> {ne}/3 -> {'WIRE' if pb >= .65 and ne >= 2 else 'do not wire'}")

    # ---------------- B: high-prob, POOL vs random among gate-open flips
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for dd, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < dd: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['POOL_p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
    S = L[L.POOL.notna() & L.POOL_p80.notna()].copy(); st = S.t.min()
    RAW = pd.read_pickle(SP + 'daily660.pkl'); C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]; idx = C_.index
    G = S[S.GATE].assign(score=lambda d: d.POOL); R = {}
    eq, tk_, _ = book(G[G.POOL >= G.POOL_p80], C_, 6, 'score'); R['POOL'] = eq.pct_change().fillna(0)[idx >= st]; fp = metrics(eq, idx >= st)
    eq, tk_a, _ = book(G, C_, 6, 'random', seed=1); R['ALLG'] = eq.pct_change().fillna(0)[idx >= st]; fa = metrics(eq, idx >= st)
    print(f"\n716b B high-prob from {st:%Y-%m-%d}: gate-open flips {len(G)}, POOL top-20% of them {int((G.POOL >= G.POOL_p80).sum())}")
    print(f"  POOL book trades {len(tk_)} | CAGR {fp['CAGR']:+.1%} Sharpe {fp['Sharpe']:.2f} maxDD {fp['MDD']:.1%}")
    print(f"  ALLG (all gate-open flips, random fill) trades {len(tk_a)} | CAGR {fa['CAGR']:+.1%} Sharpe {fa['Sharpe']:.2f} maxDD {fa['MDD']:.1%}", flush=True)
    rng = np.random.default_rng(11); rs = []
    for i in range(200):
        keep = rng.random(len(G)) < 0.2; eq, tk_r, _ = book(G[keep], C_, 6, 'random', seed=int(i)); m = metrics(eq, idx >= st); rs.append((m['Sharpe'], m['CAGR'], m['MDD'], len(tk_r)))
        if i % 50 == 49: print(f'  {i + 1} random draws', flush=True)
    rs = pd.DataFrame(rs, columns=['SH', 'CAGR', 'DD', 'n'])
    print(f"  RND20 (200 random 20% subsets): Sharpe median {rs.SH.median():.2f}, 90th pct {rs.SH.quantile(.9):.2f}, 95th {rs.SH.quantile(.95):.2f}; CAGR median {rs.CAGR.median():+.1%}; maxDD median {rs.DD.median():.1%}; POOL Sharpe percentile {np.mean(rs.SH < fp['Sharpe']):.0%}")
    O = boot(pd.DataFrame(R)); pb = np.mean(O.POOL_SH > O.ALLG_SH); dd = O.POOL_SH - O.ALLG_SH
    print(f"  bootstrap POOL minus ALLG Sharpe median {dd.median():+.2f}, 90% [{dd.quantile(.05):+.2f}, {dd.quantile(.95):+.2f}], P(POOL better) {pb:.0%}")
    print(f"  -> selector {'ADDS value' if fp['Sharpe'] > rs.SH.quantile(.9) and pb >= .8 else 'does NOT clearly add value'} over random gate-open picks")
