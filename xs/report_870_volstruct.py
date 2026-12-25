"""870: does intraday volatility structure / own IV forecast the post-flip JUMP? (IDEOLOGY 870)"""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
V = pd.read_pickle('/home/claude/data833/r870_vol.pkl'); V['t'] = pd.to_datetime(V.t)
NEW = ['HAWK', 'HAWK_UP', 'JSH', 'SQZ', 'USV', 'VAHEAD', 'ONS', 'VOV']; IVC = ['IV', 'IVRV', 'IVCH5', 'IVZ']
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -5, 5), np.clip(np.nan_to_num((b - mu) / sd), -5, 5)
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(V[V.book.eq(book) & V.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    Z['fc'] = np.expm1(Z.BASE); Z['JUMP'] = (Z.run >= .5 * Z.fc).astype(int); T = Z[Z.top].reset_index(drop=True)
    cols = NEW + (IVC if book == 'lc' else [])
    print(f"\n{'=' * 18} {book} {tf}: top fifth {len(T):,}, JUMP {T.JUMP.mean():.0%} (jump {T[T.JUMP == 1].net.mean():+.2%} vs no jump {T[T.JUMP == 0].net.mean():+.2%})")
    print("  (a) inside the top fifth, by quintile of each input (low .. high): JUMP rate | money at the flip | high fifth more jumps than low in non-bear periods")
    for c in cols:
        s = T[c]
        if s.notna().sum() < 200: continue
        S = T[s.notna()]; q = pd.qcut(S[c].rank(method='first'), 5, labels=False); jr, mm = S.groupby(q).JUMP.mean(), S.groupby(q).net.mean()
        pp = [p for p in nb(S.per.unique()) if ((q == 4) & S.per.eq(p)).sum() >= 10 and ((q == 0) & S.per.eq(p)).sum() >= 10]
        w = sum(S[(q == 4) & S.per.eq(p)].JUMP.mean() > S[(q == 0) & S.per.eq(p)].JUMP.mean() for p in pp)
        print(f"     {c:8s} jump {' '.join(f'{v:.0%}' for v in jr.values)} | money {' '.join(f'{v:+.2%}' for v in mm.values)} | {w}/{len(pp)} (n {len(S):,})")
    # (b) logistic P(JUMP): base inputs + forecast vs + new (vs + new + IV on the IV names)
    Xb = np.c_[EM._X(T).values.astype(float), T.BASE.values]; y = T.JUMP.values; mon = T.t.dt.to_period('M')
    sets = {'base': Xb, '+vol structure': np.c_[Xb, T[NEW].values.astype(float)]}
    if book == 'lc': sets['+vol structure +IV'] = np.c_[Xb, T[NEW + IVC].values.astype(float)]
    P = {k: np.full(len(T), np.nan) for k in sets}
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((T.exit < ms) & (T.t >= ms - pd.DateOffset(months=12))).values; tb = (mon == mo).values
        if tr.sum() < 150 or not tb.any() or y[tr].min() == y[tr].max(): continue
        for k, X in sets.items():
            ok_tr = tr & (np.isfinite(X).all(1) if k == '+vol structure +IV' else tr); ok_tb = tb & (np.isfinite(X).all(1) if k == '+vol structure +IV' else tb)
            if ok_tr.sum() < 100 or not ok_tb.any(): continue
            a, b = zs(X[ok_tr], X[ok_tb]); P[k][ok_tb] = LogisticRegression(C=.3, max_iter=500).fit(a, y[ok_tr]).predict_proba(b)[:, 1]
    print("  (b) P(JUMP) walk-forward 12m on the top fifth")
    for k in sets:
        m = np.isfinite(P[k]) & np.isfinite(P['base'])
        if m.sum() < 200: continue
        S = T[m].assign(p=P[k][m], p0=P['base'][m]); auc, auc0 = roc_auc_score(S.JUMP, S.p), roc_auc_score(S.JUMP, S.p0)
        skip = S.groupby('era').p.transform(lambda s: s.rank(pct=True) <= .2); G = S[~skip]; n_by = G.groupby('era').size()
        strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(e, 0)] for e, g in S.groupby('era')]); gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean()
        pp = [p for p in nb(gp.index) if p in sp.index]
        print(f"     {k:20s} n {m.sum():,} AUC {auc:.3f} (base {auc0:.3f}) | skip lowest-P(jump) fifth: jumps kept {G.JUMP.mean():.0%} vs {S.JUMP.mean():.0%} | {G.net.mean():+.2%} C2 {G.C2n.mean():+.2%} vs stricter {strict.net.mean():+.2%} C2 {strict.C2n.mean():+.2%} | beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)}")
    # (c) the run model + new inputs
    A = Z.dropna(subset=['BASE']).reset_index(drop=True); Xr = np.c_[EM._X(A).values.astype(float)]; Xn = np.c_[Xr, A[NEW].values.astype(float)]; yr = np.log1p(A.run.values); mon = A.t.dt.to_period('M')
    P0, P1 = np.full(len(A), np.nan), np.full(len(A), np.nan)
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((A.exit < ms) & (A.t >= ms - pd.DateOffset(months=12))).values; tb = (mon == mo).values
        if tr.sum() < 150 or not tb.any(): continue
        for X, Pp in ((Xr, P0), (Xn, P1)):
            a, b = zs(X[tr], X[tb]); Az = np.c_[np.ones(len(a)), a]; Pp[tb] = np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + 3 * np.eye(Az.shape[1]), Az.T @ yr[tr])
    m = np.isfinite(P0) & np.isfinite(P1); print(f"  (c) run model rho: base {spearmanr(P0[m], A.run[m])[0]:+.3f} -> + vol structure {spearmanr(P1[m], A.run[m])[0]:+.3f}")
