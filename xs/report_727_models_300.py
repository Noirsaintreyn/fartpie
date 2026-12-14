"""Report 727 (declared in IDEOLOGY.md 727): other model types as the daily-refit 300-flip learner on the high-prob book. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

MODELS = {'RF': lambda: RandomForestClassifier(n_estimators=200, max_depth=4, min_samples_leaf=10, random_state=7, n_jobs=-1),
          'HGB': lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=100, learning_rate=0.05, l2_regularization=1.0, random_state=7),
          'GNB': lambda: GaussianNB(), 'KNN': lambda: KNeighborsClassifier(n_neighbors=25, weights='distance'), 'SVM': lambda: SVC(C=1.0, kernel='rbf')}

def walk(T, feats, make, window=300):
    sc = pd.Series(np.nan, index=T.index); ex = T.sort_values('exit'); xv = ex.exit.values; day = T.t.dt.normalize()
    for d in np.sort(day.unique()):
        n = np.searchsorted(xv, d); today = T.index[day == d]
        if n < window: continue
        Wn = ex.iloc[n - window:n]
        if Wn.y.nunique() < 2: continue
        m_, s_ = Wn[feats].mean(), Wn[feats].std().replace(0, 1).fillna(1); X, Z = (Wn[feats] - m_) / s_, (T.loc[today, feats] - m_) / s_; mdl = make().fit(X, Wn.y)
        sc[today] = mdl.decision_function(Z) if isinstance(mdl, SVC) else mdl.predict_proba(Z)[:, 1]
    return sc

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); PF = FW + ['PRATE']; L['POOL'] = online(L, 't', PF); print('scored POOL', flush=True)
    for nm, mk in MODELS.items(): L[nm] = walk(L, PF, mk); print('scored', nm, flush=True)
    M = ['POOL'] + list(MODELS)
    for c in M: L[c + '_c'] = trailing_cut(L.t.values, L[c].values, 365, .8)
    S = L[L[[c for m in M for c in (m, m + '_c')]].notna().all(axis=1)].copy(); st = S.t.min(); S['y_'] = S.t.dt.year
    ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"\n727: {len(S)} candidates from {st:%Y-%m-%d}; top-20% mean net by era (all flips {' / '.join(f'{S[S.y_.between(a, b)].net.mean():+.1%}' for _, (a, b) in ERA)})")
    for c in M: top = S[c] >= S[c + '_c']; print(f"  {c:5s} " + ' / '.join(f"{S[top & S.y_.between(a, b)].net.mean():+.1%}" for _, (a, b) in ERA) + f" | win {S[top].y.mean():.0%}")
    RAW = pd.read_pickle(SP + 'daily660.pkl'); C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; eras = {'19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}; Bk, R = {}, {}
    print(f'\nBook, 6 slots, VIX gate, top 20% of each score, from {st:%Y-%m-%d}')
    for c in M:
        D = S[(S[c] >= S[c + '_c']) & S.GATE].assign(score=lambda d, c=c: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); f = metrics(eq, idx >= st)
        ev_ = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}; Bk[c] = (f, ev_); R[c] = eq.pct_change().fillna(0)[idx >= st]
        print(f"  {c:5s} trades {len(tk_)} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v:+.1%}" for k, v in ev_.items()))
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    O = pd.DataFrame([[mstats(A[ix, j])[0] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(5000))], columns=Rm.columns)
    b = Bk['POOL']
    for c in MODELS:
        x = Bk[c]; ne = sum(x[1][e] >= b[1][e] for e in eras); pb = np.mean(O[c] > O.POOL); ok = x[0]['Sharpe'] > b[0]['Sharpe'] and x[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8
        print(f"  {c} vs POOL (logistic): Sharpe {x[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {x[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep POOL'}")
