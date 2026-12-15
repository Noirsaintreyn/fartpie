"""Report 739 (IDEOLOGY 739): one pooled online learner over 15m / 1h / 4h long flips with all per-stock context (720 inputs + per-stock memory + 8 lens states + TF).
Needs scratch a720.pkl and s736.pkl. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from report_689_reversal_regime import SP
from report_713_dealer_learner import online
from report_718_intraday_learner import day_cut, mstats, book
from report_720_forest_runners import FEATS as F720
from report_736_vector_stories import LENS

E3 = (('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
TFS = ('15m', '1h', '4h')

def ec(r, a, b):
    x = r[(r.index.year >= a) & (r.index.year <= b)]; return mstats(x)[1] if len(x) > 20 else np.nan

def bootp(a, b, bd, n=2000):
    mon = bd.to_period('M'); bl = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7)
    return np.mean([mstats(a.values[ix])[0] > mstats(b.values[ix])[0] for ix in (np.concatenate([bl[k] for k in g.integers(0, len(bl), len(bl))]) for _ in range(n))])

def ogbm(T, feats, window=300, runner=False):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        Wn = ex.iloc[:np.searchsorted(xv, d)].tail(window); today = T.index[day == d]
        if len(Wn) < window: continue
        y = (Wn.net >= Wn.groupby('tf').net.transform(lambda x: x.quantile(.9))).astype(int) if runner else Wn.y
        if y.nunique() < 2: continue
        m = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=.05, subsample=.8, random_state=0).fit(Wn[feats].values, y.values)
        sc[today] = m.predict_proba(T.loc[today, feats].values)[:, 1]
    return sc

def job(T, nm, feats):
    if nm == 'P_LR300': return nm, online(T, 't', feats, window=300)
    return nm, ogbm(T, feats, window=900 if '900' in nm else 300, runner=nm.startswith('P_RUN'))

if __name__ == '__main__':
    A = pd.read_pickle(SP + 'a720.pkl'); A['t'] = pd.to_datetime(A.t); A['exit'] = pd.to_datetime(A.exit); A['y'] = (A.net > 0).astype(int)
    ST = pd.read_pickle(SP + 's736.pkl')[['tk', 't'] + [l + '_S' for l in LENS]]
    T = A.merge(ST.drop_duplicates(['tk', 't']), on=['tk', 't'], how='left').sort_values('t').reset_index(drop=True)
    for tf in TFS: T['TF_' + tf] = (T.tf == tf).astype(float)
    hw, hn = np.full(len(T), np.nan), np.zeros(len(T))                   # per-stock memory pooled over all timeframes
    for tk, g in T.groupby('tk'):
        ex = g.sort_values('exit'); xv, yv = ex.exit.values, ex.y.values
        for ix, e in zip(g.index, g.t.values): k = np.searchsorted(xv, e); mm = yv[max(0, k - 10):k]; hw[ix] = mm.mean() if len(mm) else np.nan; hn[ix] = len(mm)
    T['HWIN'], T['HN'] = hw, hn
    ev = T.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, np.zeros(len(T)); gw = gn = 0.0; p = 0
    for ix, (tk, e) in enumerate(zip(T.tk.values, T.t.values)):
        while p < len(ev) and ev[p][0] < e: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3; pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    T['PRATE'] = pr
    FX = [f for f in F720] + ['HWIN', 'HN', 'PRATE'] + [l + '_S' for l in LENS] + ['TF_' + tf for tf in TFS]
    X = T[FX].astype(float).replace([np.inf, -np.inf], np.nan).clip(-50, 50); T[FX] = X.fillna(X.median()).fillna(0)
    print(f"739: {len(T)} pooled long flips ({', '.join(f'{tf} {(T.tf == tf).sum()}' for tf in TFS)}), {len(FX)} inputs, {T.t.min():%Y-%m} -> {T.t.max():%Y-%m}", flush=True)
    V = ['P_LR300', 'P_GBM300', 'P_GBM900', 'P_RUN900']
    for nm, sc in Parallel(n_jobs=2)(delayed(job)(T, nm, FX) for nm in V): T[nm] = sc
    SUM = []; MIX = {}
    for tf in TFS:
        Q = T[T.tf == tf].copy(); cd = 365 if tf == '4h' else 90
        for v in V: Q[v + '_c'] = day_cut(Q, v, days=cd)
        S = Q[Q[V + [v + '_c' for v in V]].notna().all(axis=1)].copy(); st = S.t.min().normalize(); bd = pd.bdate_range(st, S.exit.max().normalize())
        ra, na = book(S, 'P_LR300', bd, np.random.default_rng(1)); ca = mstats(ra)
        rnd = np.array([mstats(book(S[np.random.default_rng(200 + i).random(len(S)) < .2], 'P_LR300', bd, np.random.default_rng(300 + i))[0])[0] for i in range(50)])
        print(f"\n739 {tf}: scored from {st:%Y-%m-%d} ({len(S)} flips) | ALL trades {na} CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%} | " + ' '.join(f"{e} {ec(ra, a, b):+.1%}" for e, (a, b) in E3) + f" | rand-20% median {np.median(rnd):.2f}, 90th {np.quantile(rnd, .9):.2f}", flush=True)
        for v in V:
            top = S[v] >= S[v + '_c']; r, n = book(S[top], v, bd); c = mstats(r)
            ne = sum(ec(r, a, b) >= ec(ra, a, b) for _, (a, b) in E3 if not np.isnan(ec(ra, a, b))); pb = bootp(r, ra, bd)
            ok = c[0] > np.quantile(rnd, .9) and c[0] > ca[0] and c[2] >= ca[2] and ne >= 2 and pb >= .8
            print(f"  {v:9s} top-20% mean net {S[top].net.mean():+.2%} vs all {S.net.mean():+.2%}, runners {(S[top].net >= S.net.quantile(.9)).mean():.0%} vs 10% | trades {n:4d} CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | "
                  + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3) + f" | eras >= {ne}/3, P {pb:.0%} -> {'PASS' if ok and v != 'P_LR300' else ('fail' if v != 'P_LR300' else 'reference')}", flush=True)
            SUM.append(f"{tf} {v}: {c[0]:.2f} vs ALL {ca[0]:.2f} (rand90 {np.quantile(rnd, .9):.2f}), DD {c[2]:.1%} vs {ca[2]:.1%}, P {pb:.0%} -> {'PASS' if ok and v != 'P_LR300' else '-'}")
            MIX.setdefault(v, []).append(S[top]); MIX.setdefault('ALL', []).append(S) if v == V[0] else None
        # what the pooled tree does with the higher-timeframe states on this timeframe: top-20% share of flips where the 4h vector is bear
        sel = S[S.P_GBM900 >= S.P_GBM900_c]; print(f"  P_GBM900 picks with the 4h vector BEAR: {(sel.RTH4H_S != 1).mean():.0%} of picks (vs {(S.RTH4H_S != 1).mean():.0%} of all); their mean net {sel[sel.RTH4H_S != 1].net.mean():+.2%} vs bear-4h flips not picked {S[(S.RTH4H_S != 1) & ~S.index.isin(sel.index)].net.mean():+.2%}")
    M = pd.concat(MIX['ALL']); st = M.t.min().normalize(); bd = pd.bdate_range(st, M.exit.max().normalize()); ra, na = book(M, 'P_LR300', bd, np.random.default_rng(1)); ca = mstats(ra)
    print(f"\n739 MIXED 6-slot book (all timeframes compete) from {st:%Y-%m-%d}: ALL_MIX trades {na} CAGR {ca[1]:+.1%} Sharpe {ca[0]:.2f} maxDD {ca[2]:.1%} | " + ' '.join(f"{e} {ec(ra, a, b):+.1%}" for e, (a, b) in E3))
    for v in V:
        Mv = pd.concat(MIX[v]); r, n = book(Mv, v, bd); c = mstats(r)
        print(f"  {v:9s} trades {n:4d} (15m {np.mean(Mv.tf == '15m'):.0%} of picks) CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3) + f" | P(beats ALL_MIX) {bootp(r, ra, bd):.0%}")
    print('\nSUMMARY'); print('\n'.join(SUM))
