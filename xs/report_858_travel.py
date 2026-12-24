"""858: cascade ('travel') model among non-aligned flips, and a residual autopsy (IDEOLOGY 858)."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
H = pd.read_pickle('/home/claude/data833/r853.pkl')[['book', 'tf', 'tk', 't', 'NEXT_casc', 'DAILY_casc']]; H['t'] = pd.to_datetime(H.t)
BASEIN = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST', 'AMI', 'TSF', 'BLEN', 'BDD']
ROOM = ['NX_POS', 'NX_CONS', 'NX_AGE', 'D_POS', 'D_CONS', 'D_AGE', 'OVH', 'THIN', 'POC_D', 'VAH_D', 'HI_D', 'VA_EXT', 'DAYUSED', 'DAYOPEN']
VW = ['VW_S', 'VW_W', 'AV_NX', 'AV_D']
IN = BASEIN + ROOM + VW + ['FORCE', 'FV0']
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -5, 5), np.clip(np.nan_to_num((b - mu) / sd), -5, 5)
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(H[H.book.eq(book) & H.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    cost = .0002 if book == 'lc' else .002
    print(f"\n{'=' * 20} {book} {tf}")
    # (B) residual autopsy
    res = np.log1p(Z.run) - Z.BASE; rows = []
    for c in IN:
        if Z[c].notna().sum() < 200: continue
        r_all = spearmanr(Z[c], res, nan_policy='omit')[0]; sg = [spearmanr(Z[c][Z.per.eq(p)], res[Z.per.eq(p)], nan_policy='omit')[0] for p in nb(Z.per.unique())]
        rows.append((c, r_all, sum(np.sign(s) == np.sign(r_all) for s in sg), len(sg)))
    rows.sort(key=lambda r: -abs(r[1]))
    print("  (B) inputs vs the forecast's miss (rho with log run - forecast; same sign in non-bear periods): " + ' | '.join(f'{c} {r:+.3f} ({a}/{n})' for c, r, a, n in rows[:12]))
    # (A) travel among non-aligned
    for lvl, col, flag in (('next tf', 'NEXT_casc', Z.NEXT.isin(['NEAR', 'FAR'])), ('daily', 'DAILY_casc', Z.DAILY.isin(['NEAR', 'FAR']))):
        if lvl == 'daily' and book == 'lc' and tf == '15m': continue
        if lvl == 'daily' and (book, tf) == ('sc', '4h'): continue            # next tf is already the daily
        L = Z[flag & Z[col].notna()].reset_index(drop=True); y = L[col].astype(int).values; X = L[IN].values.astype(float); mon = L.t.dt.to_period('M'); P = np.full(len(L), np.nan)
        for mo in sorted(mon.unique()):
            ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values; tb = (mon == mo).values
            if tr.sum() < 150 or not tb.any() or y[tr].min() == y[tr].max(): continue
            a, b = zs(X[tr], X[tb]); P[tb] = LogisticRegression(C=.5, max_iter=400).fit(a, y[tr]).predict_proba(b)[:, 1]
        A = L.assign(PC=P).dropna(subset=['PC']).copy(); A['net'] = A.pnl - cost
        A['PROD'] = np.expm1(A.BASE) * A.PC; A['RSUM'] = A.groupby('era').BASE.rank(pct=True) + A.groupby('era').PC.rank(pct=True)
        cas = A[col].astype(bool)
        print(f"  (A) cascade to the {lvl} among flips where it is not bull: {len(A):,} flips, {cas.mean():.0%} cascade | money if it cascades {A[cas].net.mean():+.2%} vs not {A[~cas].net.mean():+.2%}"
              f" | AUC of P(cascade) {roc_auc_score(cas, A.PC):.3f} (forecast alone {roc_auc_score(cas, A.BASE):.3f})")
        tops = {}
        for k in ('BASE', 'PC', 'PROD', 'RSUM'):
            t5 = A.groupby('era')[k].transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5); S = A[t5]; tops[k] = S.groupby('per').net.mean()
            pp = nb(tops[k].index)
            print(f"      top fifth by {k:4s}: cascade {S[col].mean():.0%} | run {S.run.median():.1%} | flip {S.net.mean():+.2%} C2 {S.C2n.mean():+.2%}" + ('' if k == 'BASE' else f" | > BASE {sum(tops[k].get(p, -9) > tops['BASE'].get(p, 9) for p in pp)}/{len(pp)}")
                  + f" | {' '.join(f'{p} {v:+.2%}' for p, v in tops[k].items())}")
        if (book, tf) == ('lc', '15m'):
            T = Z[Z.top]; keep = T[T.NEXT != 'ALIGNED']; n_by = keep.groupby('era').size(); FILT = keep
            for k in ('PROD', 'RSUM'):
                S = pd.concat([g[g[k].rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in A.groupby('era')]); sp, fp = S.groupby('per').net.mean(), (FILT.pnl - cost).groupby(FILT.per).mean()
                print(f"      equal count vs FILTER ({len(FILT):,}): {k} {S.net.mean():+.2%} C2 {S.C2n.mean():+.2%} vs FILTER {(FILT.pnl - cost).mean():+.2%} C2 {FILT.C2n.mean():+.2%} | beats FILTER {sum(sp.get(p, -9) > fp.get(p, 9) for p in nb(sp.index))}/{len(nb(sp.index))}")
