"""855: non-linear forms (interactions, money target, MLP) for HTF state in the expected-move ranking vs the 853 hand gate (IDEOLOGY 855)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
from sklearn.neural_network import MLPRegressor
F = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; F = F[F.side == 1]
H = pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't', 'NEXT', 'DAILY', 'FORCE', 'NEXT_casc', 'C2']]
A = F.merge(H, on=['book', 'tf', 'tk', 't'], how='inner')
A['H_AL'] = (A.NEXT == 'ALIGNED').astype(float); A['H_NE'] = (A.NEXT == 'NEAR').astype(float); A['D_BU'] = (A.DAILY == 'ALIGNED').astype(float); A['FOR'] = A.FORCE.astype(float)
HT = ['H_AL', 'H_NE', 'D_BU', 'FOR']
LATE = {('lc', '15m'): lambda L: L.NEXT == 'ALIGNED', ('sc', '1h'): lambda L: L.NEXT == 'FAR', ('lc', '1h'): lambda L: L.DAILY != 'ALIGNED', ('sc', '4h'): lambda L: L.DAILY != 'ALIGNED'}
def zs(a, b):
    mu, sd = a.mean(0), a.std(0); sd[sd == 0] = 1; return (a - mu) / sd, (b - mu) / sd
def ridge(a, y, b, lam=1.0):
    Az = np.c_[np.ones(len(a)), a]; return np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y)
def wins(y, ref): lo, hi = np.nanpercentile(ref, [1, 99]); return np.clip(y, lo, hi)
for (book, tf), L in A.groupby(['book', 'tf']):
    L = L.reset_index(drop=True); cost = .0002 if book == 'lc' else .002
    Xb = EM._X(L).values.astype(float); D = L[HT].values; Xi = np.c_[Xb, D, np.einsum('ij,ik->ijk', Xb, D).reshape(len(L), -1)]; Xm = np.c_[Xb, D]
    yr = np.log1p(L.run.values); ym = L.pnl.values - cost
    ok = np.isfinite(Xi).all(1) & np.isfinite(yr) & np.isfinite(ym); mon = L.t.dt.to_period('M'); qtr = L.t.dt.to_period('Q')
    P = {k: np.full(len(L), np.nan) for k in ('BASE', 'INT', 'INT$', 'MLP', 'MLP$')}
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values & ok; tb = (mon == mo).values & ok
        if tr.sum() < 150 or not tb.any(): continue
        a, b = zs(Xb[tr], Xb[tb]); P['BASE'][tb] = ridge(a, yr[tr], b)
        a, b = zs(Xi[tr], Xi[tb]); P['INT'][tb] = ridge(a, yr[tr], b, 5.0); P['INT$'][tb] = ridge(a, wins(ym[tr], ym[tr]), b, 5.0)
    for q in sorted(qtr.unique()):
        qs = q.to_timestamp(); tr = ((L.exit < qs) & (L.t >= qs - pd.DateOffset(months=24))).values & ok; tb = (qtr == q).values & ok
        if tr.sum() < 300 or not tb.any(): continue
        a, b = zs(Xm[tr], Xm[tb])
        for k, y in (('MLP', yr[tr]), ('MLP$', wins(ym[tr], ym[tr]))):
            mu, sd = y.mean(), y.std() or 1
            m = MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1e-3, learning_rate_init=1e-3, max_iter=60, early_stopping=True, n_iter_no_change=6, random_state=7).fit(a, (y - mu) / sd)
            P[k][tb] = m.predict(b)
    Z = L.assign(**P).dropna(subset=list(P)).copy()
    late = LATE[(book, tf)](Z).values; Z['GATE'] = Z.BASE.rank(pct=True) - 2 * late
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era; Z['net'] = Z.pnl - cost
    print(f"\n{book} {tf}: {len(Z):,} flips scored, {late.mean():.0%} late by the 853 rule")
    tops = {}
    for k in ('BASE', 'GATE', 'INT', 'INT$', 'MLP', 'MLP$'):
        qn = Z.groupby('era')[k].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); top = Z[qn == 5]; tops[k] = top.groupby('per').net.mean().to_dict()
        nb = [pp for pp in tops[k] if pp not in ('2018', '2022')]
        vs = lambda ref: sum(tops[k][pp] > tops[ref].get(pp, -9) for pp in nb)
        print(f"   {k:5s} rho run {spearmanr(Z[k], Z.run)[0]:+.3f} money {spearmanr(Z[k], Z.net)[0]:+.3f} | top fifth: run {top.run.median():.1%} late {late[(qn == 5).values].mean():.0%}"
              f" | flip {top.net.mean():+.2%} C2 {(top.C2 - cost).mean():+.2%}" + ('' if k == 'BASE' else f" | > BASE {vs('BASE')}/{len(nb)}") + ('' if k in ('BASE', 'GATE') else f" > GATE {vs('GATE')}/{len(nb)}")
              + f" | {' '.join(f'{pp} {v:+.2%}' for pp, v in tops[k].items())}")
    Z[['book', 'tf', 'tk', 't', 'run', 'net', 'C2', 'NEXT', 'DAILY'] + list(P) + ['GATE']].to_pickle(f'/home/claude/data833/r855_{book}_{tf}.pkl')
