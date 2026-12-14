"""Report 729 (declared in IDEOLOGY.md 729): SVMs that learn as they go with overall + stock-specific memory, on the high-prob daily flips. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive, yclose
from report_713b_greeks_only import trailing_cut
from sklearn.linear_model import SGDClassifier
from sklearn.kernel_approximation import RBFSampler
from sklearn.svm import SVC

def mstats(r):
    r = np.asarray(r); e = np.cumprod(1 + r); y = len(r) / 252; return r.mean() / r.std() * np.sqrt(252), e[-1] ** (1 / y) - 1, (e / np.maximum.accumulate(e) - 1).min()

class Running:
    """running mean / variance (Welford, batched)"""
    def __init__(s, k): s.n, s.m, s.M2 = 0, np.zeros(k), np.zeros(k)
    def add(s, X):
        for x in X: s.n += 1; d = x - s.m; s.m += d / s.n; s.M2 += d * (x - s.m)
    def z(s, X): return (X - s.m) / np.sqrt(np.where(s.M2 > 0, s.M2 / max(s.n - 1, 1), 1.0))

def sgd(): return SGDClassifier(loss='hinge', alpha=1e-4, average=True, random_state=7)

if __name__ == '__main__':
    from report_697_highprob_book import book, metrics
    from report_705_online_learner import FW
    L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
    ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
    for d, g in L.groupby('t'):
        while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
        b = gw / gn if gn else 0.3
        for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
    L['PRATE'] = pd.Series(pr); F = FW + ['PRATE']; X = L[F].values.astype(float); Y = L.y.values; TK = L.tk.values
    L['POOL'] = online(L, 't', F); print('scored POOL', flush=True)
    # ---- online passes (OSVM_LIN, OSVM_RBF, HIER)
    order = np.argsort(L.exit.values, kind='stable'); xv = L.exit.values[order]; rs = Running(len(F)); rbf = RBFSampler(gamma=0.01, n_components=300, random_state=7).fit(np.zeros((1, len(F))))
    lin, ker, per, cnt = sgd(), sgd(), {}, {}; npos = nneg = 0; seen = 0; sc = {k: np.full(len(L), np.nan) for k in ('OSVM_LIN', 'OSVM_RBF', 'HIER')}
    day = L.t.dt.normalize().values
    for d in np.unique(day):
        k = np.searchsorted(xv, d)
        if k > seen:
            new = order[seen:k]; rs.add(X[new]); Z = rs.z(X[new]); yy = Y[new]; npos += yy.sum(); nneg += len(yy) - yy.sum()
            w = np.where(yy == 1, nneg / max(npos, 1), 1.0)
            lin.partial_fit(Z, yy, classes=[0, 1], sample_weight=w); ker.partial_fit(rbf.transform(Z), yy, classes=[0, 1], sample_weight=w)
            for tk in np.unique(TK[new]):
                m = TK[new] == tk; per.setdefault(tk, sgd()).partial_fit(Z[m], yy[m], classes=[0, 1], sample_weight=w[m]); cnt[tk] = cnt.get(tk, 0) + int(m.sum())
            seen = k
        if seen < 300: continue
        cur = np.where(day == d)[0]; Zc = rs.z(X[cur]); g_ = lin.decision_function(Zc)
        sc['OSVM_LIN'][cur] = g_; sc['OSVM_RBF'][cur] = ker.decision_function(rbf.transform(Zc))
        for j, i in enumerate(cur):
            tk = TK[i]; n = cnt.get(tk, 0); sc['HIER'][i] = g_[j] + (n / (n + 20)) * (per[tk].decision_function(Zc[j:j + 1])[0] - g_[j]) if n > 0 else g_[j]
    for k_, v in sc.items(): L[k_] = v
    print('scored online SVMs', flush=True)
    # ---- SVM300S: last 300 overall + the stock's own history (x3), refit per stock each morning
    s3 = np.full(len(L), np.nan)
    for d in np.unique(day):
        k = np.searchsorted(xv, d)
        if k < 300: continue
        W = order[k - 300:k]; hist = order[:k]; cur = np.where(day == d)[0]
        for tk in np.unique(TK[cur]):
            own = hist[TK[hist] == tk]; idx_tr = np.unique(np.r_[W, own]); wt = np.where(TK[idx_tr] == tk, 3.0, 1.0)
            if len(np.unique(Y[idx_tr])) < 2: continue
            m_, s_ = X[idx_tr].mean(0), X[idx_tr].std(0); s_ = np.where(s_ > 0, s_, 1.0)
            mdl = SVC(kernel='rbf', C=1.0, gamma=0.01, class_weight='balanced').fit((X[idx_tr] - m_) / s_, Y[idx_tr], sample_weight=wt)
            ci = cur[TK[cur] == tk]; s3[ci] = mdl.decision_function((X[ci] - m_) / s_)
    L['SVM300S'] = s3; print('scored SVM300S', flush=True)
    M = ['POOL', 'OSVM_LIN', 'OSVM_RBF', 'SVM300S', 'HIER']
    for c in M: L[c + '_c'] = trailing_cut(L.t.values, L[c].values, 365, .8)
    S = L[L[[c for m in M for c in (m, m + '_c')]].notna().all(axis=1)].copy(); st = S.t.min(); S['y_'] = S.t.dt.year
    ERA = (('2018', (2018, 2018)), ('19-21', (2019, 2021)), ('22-23', (2022, 2023)), ('24-26', (2024, 2026)))
    print(f"\n729: {len(S)} candidates from {st:%Y-%m-%d}; top-20% mean net by era (all flips {' / '.join(f'{S[S.y_.between(a, b)].net.mean():+.1%}' for _, (a, b) in ERA)})")
    for c in M: top = S[c] >= S[c + '_c']; print(f"  {c:9s} " + ' / '.join(f"{S[top & S.y_.between(a, b)].net.mean():+.1%}" for _, (a, b) in ERA) + f" | win {S[top].y.mean():.0%}")
    RAW = pd.read_pickle(SP + 'daily660.pkl'); C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk))}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
    vx = yclose('^VIX'); vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
    idx = C_.index; eras = {'19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}; Bk, R = {}, {}
    print(f'\nBook, 6 slots, VIX gate, top 20% of each score, from {st:%Y-%m-%d}')
    for c in M:
        D = S[(S[c] >= S[c + '_c']) & S.GATE].assign(score=lambda d, c=c: d[c]); eq, tk_, _ = book(D, C_, 6, 'score'); f = metrics(eq, idx >= st)
        ev_ = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}; Bk[c] = (f, ev_); R[c] = eq.pct_change().fillna(0)[idx >= st]
        print(f"  {c:9s} trades {len(tk_)} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v:+.1%}" for k, v in ev_.items()))
    Rm = pd.DataFrame(R); mon = Rm.index.to_period('M'); blocks = [np.where(mon == m)[0] for m in mon.unique()]; g = np.random.default_rng(7); A = Rm.values
    O = pd.DataFrame([[mstats(A[ix, j])[0] for j in range(A.shape[1])] for ix in (np.concatenate([blocks[k] for k in g.integers(0, len(blocks), len(blocks))]) for _ in range(5000))], columns=Rm.columns)
    b = Bk['POOL']
    for c in M[1:]:
        x = Bk[c]; ne = sum(x[1][e] >= b[1][e] for e in eras); pb = np.mean(O[c] > O.POOL); ok = x[0]['Sharpe'] > b[0]['Sharpe'] and x[0]['MDD'] >= b[0]['MDD'] and ne >= 2 and pb >= .8
        print(f"  {c} vs POOL: Sharpe {x[0]['Sharpe']:.2f} vs {b[0]['Sharpe']:.2f}, maxDD {x[0]['MDD']:.1%} vs {b[0]['MDD']:.1%}, eras >= {ne}/3, bootstrap P(better) {pb:.0%} -> {'REPLACE' if ok else 'keep POOL'}")
