"""872: option skew (level and change into the flip) vs the post-flip JUMP on large-cap flips (IDEOLOGY 872)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
K = pd.read_pickle('/home/claude/data867/skew872.pkl'); K = K[K.ATM.between(.03, 3)].copy()
K['dRR5'] = K.groupby('tk').RR25.diff(5); K['dATM5'] = K.groupby('tk').ATM.transform(lambda s: np.log(s / s.shift(5)))
K['RRZ'] = K.groupby('tk').RR25.transform(lambda s: (s - s.rolling(252, min_periods=120).mean()) / s.rolling(252, min_periods=120).std())
K['CSHZ'] = K.groupby('tk').CSH.transform(lambda s: (s - s.rolling(60, min_periods=30).mean()) / s.rolling(60, min_periods=30).std())
SK = ['RR25', 'RRZ', 'dRR5', 'dATM5', 'CSHZ']
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -5, 5), np.clip(np.nan_to_num((b - mu) / sd), -5, 5)
for book, tf in (('lc', '15m'), ('lc', '1h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')); Z = Z[Z.tk.isin(K.tk.unique())].copy()
    Z['d0'] = Z.t.dt.normalize(); Z = Z.sort_values('d0')
    Ks = K.rename(columns={'day': 'kd'}); Ks['kd'] = pd.to_datetime(Ks.kd).astype('datetime64[ns]'); Ks = Ks.sort_values('kd'); Z['d0'] = Z.d0.astype('datetime64[ns]')
    Z = pd.merge_asof(Z, Ks[['tk', 'kd'] + SK], left_on='d0', right_on='kd', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).reset_index(drop=True)
    Z['fc'] = np.expm1(Z.BASE); Z['JUMP'] = (Z.run >= .5 * Z.fc).astype(int)
    for nm, T in (('top fifth', Z[Z.top].reset_index(drop=True)), ('all flips', Z.reset_index(drop=True))):
        T = T[T.RR25.notna()].reset_index(drop=True)
        print(f"\n== {book} {tf} {nm} with skew: {len(T):,} flips, {T.tk.nunique()} names, {T.t.min():%Y-%m} -> {T.t.max():%Y-%m} | JUMP {T.JUMP.mean():.0%}")
        for c in SK:
            S = T[T[c].notna()]
            if len(S) < 300: continue
            q = pd.qcut(S[c].rank(method='first'), 5, labels=False); jr, mm = S.groupby(q).JUMP.mean(), S.groupby(q).net.mean(); rk = (S.net / S.ATRP).groupby(q).mean()
            pp = [p for p in nb(S.per.unique()) if ((q == 4) & S.per.eq(p)).sum() >= 10 and ((q == 0) & S.per.eq(p)).sum() >= 10]
            wj = sum(S[(q == 4) & S.per.eq(p)].JUMP.mean() > S[(q == 0) & S.per.eq(p)].JUMP.mean() for p in pp); wm = sum(S[(q == 4) & S.per.eq(p)].net.mean() > S[(q == 0) & S.per.eq(p)].net.mean() for p in pp)
            print(f"   {c:6s} (low..high) jump {' '.join(f'{v:.0%}' for v in jr.values)} | money {' '.join(f'{v:+.2%}' for v in mm.values)} | per ATR {' '.join(f'{v:+.3f}' for v in rk.values)} | high > low: jumps {wj}/{len(pp)}, money {wm}/{len(pp)}")
        if nm != 'top fifth': continue
        Xb = np.c_[EM._X(T).values.astype(float), T.BASE.values]; Xs = np.c_[Xb, T[SK].values.astype(float)]; y = T.JUMP.values; mon = T.t.dt.to_period('M'); P0, P1 = np.full(len(T), np.nan), np.full(len(T), np.nan)
        for mo in sorted(mon.unique()):
            ms = mo.to_timestamp(); tr = ((T.exit < ms) & (T.t >= ms - pd.DateOffset(months=12))).values; tb = (mon == mo).values
            if tr.sum() < 150 or not tb.any() or y[tr].min() == y[tr].max(): continue
            for X, P in ((Xb, P0), (Xs, P1)):
                a, b = zs(X[tr], X[tb]); P[tb] = LogisticRegression(C=.3, max_iter=500).fit(a, y[tr]).predict_proba(b)[:, 1]
        m = np.isfinite(P0) & np.isfinite(P1); S = T[m].assign(p0=P0[m], p1=P1[m])
        print(f"   P(JUMP) AUC: base {roc_auc_score(S.JUMP, S.p0):.3f} -> + skew {roc_auc_score(S.JUMP, S.p1):.3f} (n {m.sum():,})")
        for g, lab in (('dRR5', 'skip the most PUT-ward skew change fifth'), ('RRZ', 'skip the most put-skewed fifth (own z)'), ('p1', 'skip the lowest P(JUMP) fifth (with skew)')):
            S2 = S if g == 'p1' else T[T[g].notna()]
            bad = S2.groupby('era')[g].transform(lambda s: s.rank(pct=True) <= .2); G = S2[~bad]; n_by = G.groupby('era').size()
            strict = pd.concat([x[x.BASE.rank(ascending=False, method='first') <= n_by.get(e, 0)] for e, x in S2.groupby('era')]); gp, sp = G.groupby('per').net.mean(), strict.groupby('per').net.mean()
            pp = [p for p in nb(gp.index) if p in sp.index]
            print(f"   {lab:42s}: skipped {S2[bad].net.mean():+.2%} | kept {G.net.mean():+.2%} C2 {G.C2n.mean():+.2%} vs stricter {strict.net.mean():+.2%} C2 {strict.C2n.mean():+.2%} | beats stricter {sum(gp[p] > sp[p] for p in pp)}/{len(pp)}")
