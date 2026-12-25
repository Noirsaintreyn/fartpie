"""871: (A) IV in the size model, (B) reward / risk ranking (IDEOLOGY 871)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
V = pd.read_pickle('/home/claude/data833/r870_vol.pkl'); V['t'] = pd.to_datetime(V.t); R = pd.read_pickle('/home/claude/data833/r871_risk.pkl'); R['t'] = pd.to_datetime(R.t)
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -5, 5), np.clip(np.nan_to_num((b - mu) / sd), -5, 5)
def wf_ridge(A, X, y, months=12, lam=3.0):
    mon = A.t.dt.to_period('M'); P = np.full(len(A), np.nan)
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((A.exit < ms) & (A.t >= ms - pd.DateOffset(months=months))).values & np.isfinite(X).all(1); tb = (mon == mo).values & np.isfinite(X).all(1)
        if tr.sum() < 150 or not tb.any(): continue
        a, b = zs(X[tr], X[tb]); Az = np.c_[np.ones(len(a)), a]; P[tb] = np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y[tr])
    return P
def top_stats(A, col, lab, ref=None):
    t5 = A.groupby('era')[col].transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5); S = A[t5]; fk = S.run < .5 * S.fc
    bp = S.groupby('per').net.mean(); line = (f"     {lab:30s} top fifth: run {S.run.median():.1%} risk {S.risk.median():.2%} | fake-outs {fk.mean():.0%} costing {S[fk].net.mean():+.2%} | jumps {S[~fk].net.mean():+.2%}"
                                             f" | flip {S.net.mean():+.2%} C2 {S.C2n.mean():+.2%}")
    if ref is not None: line += f" | > forecast {sum(bp.get(p, -9) > ref.get(p, 9) for p in nb(bp.index))}/{len(nb(bp.index))}"
    print(line + ' | ' + ' '.join(f"{p} {v:+.2%}" for p, v in bp.items())); return bp
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(V[V.book.eq(book) & V.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    Z = Z.merge(R[R.book.eq(book) & R.tf.eq(tf)][['tk', 't', 'risk']], on=['tk', 't'], how='left').dropna(subset=['BASE', 'risk']).reset_index(drop=True)
    Z['fc'] = np.expm1(Z.BASE); Z['RR'] = Z.fc / Z.risk; Z['W_L'] = Z.fc - Z.risk
    print(f"\n{'=' * 18} {book} {tf}: {len(Z):,} flips | median risk {Z.risk.median():.2%}, forecast {Z.fc.median():.2%}, RR {Z.RR.median():.2f}")
    # (B) reward / risk
    print("  (B) ranking (all flips, top fifth within era)")
    ref = top_stats(Z, 'BASE', 'forecast run (current)')
    top_stats(Z, 'RR', 'forecast / risk', ref); top_stats(Z, 'W_L', 'forecast - risk', ref)
    if 'IV' in Z and Z.IV.notna().sum() > 2000:
        Zi = Z[Z.IV.notna()].copy(); Zi['RRIV'] = (Zi.IV / np.sqrt(252)) / Zi.risk; print("     -- IV names only:"); r0 = top_stats(Zi, 'BASE', 'forecast run (IV names)'); top_stats(Zi, 'RRIV', 'implied daily move / risk', r0); top_stats(Zi, 'RR', 'forecast / risk (IV names)', r0)
    T = Z[Z.top].copy(); q = T.groupby('era').RR.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False)); fk = T.run < .5 * T.fc
    print(f"     inside the forecast's top fifth, by RR fifth (low..high): money {' '.join(f'{v:+.2%}' for v in T.groupby(q).net.mean())} | fake-outs {' '.join(f'{v:.0%}' for v in fk.groupby(q).mean())} | fake-out cost {' '.join(f'{v:+.2%}' for v in T[fk].groupby(q[fk]).net.mean())}")
    G = T[q > 0]; n_by = G.groupby('era').size(); strict = pd.concat([g[g.BASE.rank(ascending=False, method='first') <= n_by.get(e, 0)] for e, g in T.groupby('era')]); gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean()
    print(f"     skip the lowest-RR fifth of the top fifth: {G.net.mean():+.2%} C2 {G.C2n.mean():+.2%} vs stricter {strict.net.mean():+.2%} C2 {strict.C2n.mean():+.2%} | beats stricter {sum(gp[p] > sp[p] for p in nb(gp.index) if p in sp.index)}/{len([p for p in nb(gp.index) if p in sp.index])}")
    # (A) IV in the size model
    if book == 'lc':
        A = Z[Z.IV.notna() & Z.IVRV.notna()].reset_index(drop=True); y = np.log1p(A.run.values); Xb = EM._X(A).values.astype(float)
        IVX = np.c_[np.log(A.IV), np.log(A.IVRV), A.IVCH5.fillna(0), A.IVZ.fillna(0)]
        rvcols = [EM.FEAT.index(c) for c in ('ATRP', 'RVd', 'RVw', 'RVm')]; Xiv_only = np.c_[np.delete(Xb, rvcols, axis=1), IVX]
        P = {'base (RV)': wf_ridge(A, Xb, y), 'base + IV': wf_ridge(A, np.c_[Xb, IVX], y), 'IV instead of RV': wf_ridge(A, Xiv_only, y)}
        print(f"  (A) size model on the IV names ({len(A):,} flips, {A.tk.nunique()} names)")
        for k, p in P.items():
            m = np.isfinite(p); S = A[m].assign(p=p[m]); t5 = S.groupby('era').p.transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5); T5 = S[t5]
            print(f"     {k:18s} rho {spearmanr(S.p, S.run)[0]:+.3f} | top fifth run {T5.run.median():.1%} flip {T5.net.mean():+.2%} C2 {T5.C2n.mean():+.2%} | by year " + ' '.join(f"{y_} {v:+.2%}" for y_, v in T5.groupby(T5.t.dt.year).net.mean().items()))
