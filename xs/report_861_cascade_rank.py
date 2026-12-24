"""861: rank flips on the travel past the next timeframe's trigger (IDEOLOGY 861)."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
C = pd.read_pickle('/home/claude/data833/r861_casc.pkl'); C['t'] = pd.to_datetime(C.t)
BASEIN = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST', 'AMI', 'TSF', 'BLEN', 'BDD']
ROOM = ['NX_POS', 'NX_CONS', 'NX_AGE', 'D_POS', 'D_CONS', 'D_AGE', 'OVH', 'THIN', 'POC_D', 'VAH_D', 'HI_D', 'VA_EXT', 'DAYUSED', 'DAYOPEN']
VW = ['VW_S', 'VW_W', 'AV_NX', 'AV_D']
def nb(idx): return [p for p in sorted(idx) if p not in ('2018', '2022')]
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -5, 5), np.clip(np.nan_to_num((b - mu) / sd), -5, 5)
def ridge(a, y, b, lam=3.0):
    Az = np.c_[np.ones(len(a)), a]; return np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y)
NXS = {('lc', '15m'): ['N30', 'N45', 'N1h'], ('lc', '1h'): ['N4h'], ('sc', '1h'): ['N4h'], ('sc', '4h'): ['ND']}
for (book, tf), nxs in NXS.items():
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(C[C.book.eq(book) & C.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    cost = .0002 if book == 'lc' else .002; print(f"\n{'=' * 20} {book} {tf}")
    for nm in nxs:
        L = Z[Z[f'{nm}_AL'].eq(False) & Z[f'{nm}_TGT'].notna()].reset_index(drop=True)
        IN = BASEIN + ROOM + VW + ['FORCE', 'FV0', 'D_BU', f'{nm}_TRIG', f'{nm}_ATRP'] + (['H_AL'] if nm != 'N1h' else [])
        X = L[IN].values.astype(float); X[:, IN.index(f'{nm}_TRIG')] = np.log1p(np.clip(L[f'{nm}_TRIG'].values, 0, None)); y = np.clip(L[f'{nm}_TGT'].values, -1, 2)
        mon = L.t.dt.to_period('M'); P = np.full(len(L), np.nan)
        for mo in sorted(mon.unique()):
            ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values; tb = (mon == mo).values
            if tr.sum() < 150 or not tb.any(): continue
            a, b = zs(X[tr], X[tb]); P[tb] = ridge(a, y[tr], b)
        A = L.assign(TG=P).dropna(subset=['TG']).copy(); A['RSUM'] = A.groupby('era').BASE.rank(pct=True) + A.groupby('era').TG.rank(pct=True)
        cas = A[f'{nm}_CASC'].astype(bool)
        print(f"  next tf {nm[1:]}: {len(A):,} flips where it is not bull | cascade {cas.mean():.0%} (money {A[cas].net.mean():+.2%} vs {A[~cas].net.mean():+.2%}) | trigger median {A[f'{nm}_TRIG'].median():+.2%}"
              f" | rho with travel past trigger: forecast {spearmanr(A.BASE, A[f'{nm}_TGT'])[0]:+.3f}, travel model {spearmanr(A.TG, A[f'{nm}_TGT'])[0]:+.3f}")
        tops = {}
        for k in ('BASE', 'TG', 'RSUM'):
            t5 = A.groupby('era')[k].transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5); S = A[t5]; tops[k] = S.groupby('per').net.mean(); pp = nb(tops[k].index)
            print(f"     top fifth by {('forecast' if k == 'BASE' else 'travel model' if k == 'TG' else 'both (rank sum)'):16s}: cascade {S[f'{nm}_CASC'].mean():.0%} | travel past trigger {S[f'{nm}_TGT'].median():+.2%} | run {S.run.median():.1%}"
                  f" | flip {S.net.mean():+.2%} C2 {S.C2n.mean():+.2%}" + ('' if k == 'BASE' else f" | > forecast {sum(tops[k].get(p, -9) > tops['BASE'].get(p, 9) for p in pp)}/{len(pp)}")
                  + f" | {' '.join(f'{p} {v:+.2%}' for p, v in tops[k].items())}")
        if (book, tf) == ('lc', '15m') and nm == 'N1h':
            T = Z[Z.top]; FILT = T[T.N1h_AL.eq(False)]; n_by = FILT.groupby('era').size(); fp = FILT.groupby('per').net.mean()
            for k in ('TG', 'RSUM'):
                S = pd.concat([g[g[k].rank(ascending=False, method='first') <= n_by.get(era, 0)] for era, g in A.groupby('era')]); sp = S.groupby('per').net.mean()
                print(f"     equal count vs FILTER ({len(FILT):,}): {k} {S.net.mean():+.2%} C2 {S.C2n.mean():+.2%} vs FILTER {FILT.net.mean():+.2%} C2 {FILT.C2n.mean():+.2%} | beats FILTER {sum(sp.get(p, -9) > fp.get(p, 9) for p in nb(sp.index))}/{len(nb(sp.index))}")

print("\n\n861b: (1) money per unit of risk (flip-entry return / daily ATR%) for each top fifth; (2) TWO-STAGE: inside the forecast's top fifth, the half the travel model ranks higher vs the forecast's own stricter half (same count)")
for (book, tf), nxs in NXS.items():
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')).merge(C[C.book.eq(book) & C.tf.eq(tf)].drop(columns=['book', 'tf']), on=['tk', 't'], how='left')
    for nm in nxs:
        L = Z[Z[f'{nm}_AL'].eq(False) & Z[f'{nm}_TGT'].notna()].reset_index(drop=True)
        IN = BASEIN + ROOM + VW + ['FORCE', 'FV0', 'D_BU', f'{nm}_TRIG', f'{nm}_ATRP'] + (['H_AL'] if nm != 'N1h' else [])
        X = L[IN].values.astype(float); X[:, IN.index(f'{nm}_TRIG')] = np.log1p(np.clip(L[f'{nm}_TRIG'].values, 0, None)); y = np.clip(L[f'{nm}_TGT'].values, -1, 2)
        mon = L.t.dt.to_period('M'); P = np.full(len(L), np.nan)
        for mo in sorted(mon.unique()):
            ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values; tb = (mon == mo).values
            if tr.sum() < 150 or not tb.any(): continue
            a, b = zs(X[tr], X[tb]); P[tb] = ridge(a, y[tr], b)
        A = L.assign(TG=P).dropna(subset=['TG']).copy(); A['risk'] = A.net / A.ATRP
        line = []
        for k in ('BASE', 'TG'):
            t5 = A.groupby('era')[k].transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5); S = A[t5]; rp = S.groupby('per').risk.mean(); line.append((k, S.risk.mean(), rp))
        pp = nb(line[0][2].index)
        T = A[A.groupby('era').BASE.transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 5)]
        two = T[T.groupby('era').TG.transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 2)]; st = T[T.groupby('era').BASE.transform(lambda s: s.rank(ascending=False, method='first') <= len(s) // 2)]
        tp, sp = two.groupby('per').net.mean(), st.groupby('per').net.mean()
        print(f"  {book} {tf} -> {nm[1:]}: per unit of risk forecast {line[0][1]:+.3f} vs travel {line[1][1]:+.3f} ATR (travel better {sum(line[1][2].get(p, -9) > line[0][2].get(p, 9) for p in pp)}/{len(pp)})"
              f" | two-stage: travel half {two.net.mean():+.2%} C2 {two.C2n.mean():+.2%} (cascade {two[f'{nm}_CASC'].mean():.0%}) vs stricter forecast half {st.net.mean():+.2%} C2 {st.C2n.mean():+.2%} (cascade {st[f'{nm}_CASC'].mean():.0%})"
              f" | better {sum(tp.get(p, -9) > sp.get(p, 9) for p in nb(tp.index))}/{len(nb(tp.index))} | {' '.join(f'{p} {tp.get(p, np.nan):+.2%}/{sp.get(p, np.nan):+.2%}' for p in sorted(tp.index))}")
