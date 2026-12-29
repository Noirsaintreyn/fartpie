"""914 (declared in IDEOLOGY before results): remake the high-prob and big-move books from flip order flow, entropy and volatility. Run from the repo root: python3 xs/report_914_remake_books.py"""
import sys, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data912/out/cand913.pkl')
F = pd.read_pickle('/home/claude/data907/out/flips907.pkl')['F1'][['tk', 'entry', 'h1', 'yz20']].drop_duplicates(['tk', 'entry', 'h1']); C = C.merge(F, on=['tk', 'entry', 'h1'], how='left')
C['FH0'] = C.FH.fillna(0.0); C['FHK'] = C.FH.notna().astype(float); C['h1f'] = C.h1.astype(float); C['green'] = (C.ret > 0).astype(int); C['mfe_pct'] = C.mfe_atr * C.DATRP
X = ['OI4', 'H', 'ATRP15', 'DATRP', 'yz20', 'RVOL15', 'STR15', 'NEAR', 'FH0', 'FHK', 'h1f']
C['m'] = C.entry.dt.to_period('M'); months = sorted(C.m.unique()); start = C.m.min() + 12
MODELS = {'HP_LIN': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
          'HP_HGB': lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=.05, min_samples_leaf=100, random_state=0),
          'BM_LIN': lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
          'BM_HGB': lambda: HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=.05, min_samples_leaf=100, random_state=0)}
for k in MODELS: C['S_' + k] = np.nan; C['P_' + k] = np.nan
C['P_RATIO'] = np.nan; CUT = {}
for mm in months:
    if mm < start: continue
    ms = mm.to_timestamp(); W = C[(C.m >= mm - 12) & (C.m < mm) & (C.exit < ms)].copy(); Q = C.m == mm
    med = W[X].median(); Wx = W[X].fillna(med); Qx = C.loc[Q, X].fillna(med)
    lo, hi = W.mfe_pct.quantile(.01), W.mfe_pct.quantile(.99); Wb = W.dropna(subset=['mfe_pct']); yb = Wb.mfe_pct.clip(lo, hi)
    C.loc[Q, 'P_RATIO'] = np.searchsorted(np.sort(W.RATIO.values), C.loc[Q, 'RATIO'].values) / len(W)
    for k, mk in MODELS.items():
        mdl = mk()
        if k.startswith('HP'):
            mdl.fit(Wx, W.green); s_in = mdl.predict_proba(Wx)[:, 1]; s = mdl.predict_proba(Qx)[:, 1]
        else:
            mdl.fit(Wb[X].fillna(med), yb); s_in = mdl.predict(Wx); s = mdl.predict(Qx)
        C.loc[Q, 'S_' + k] = s; C.loc[Q, 'P_' + k] = np.searchsorted(np.sort(s_in), s) / len(s_in); CUT[(k, mm)] = np.median(s_in)
print(f"scored {C.S_HP_LIN.notna().sum()} of {len(C)} flips from {start}", flush=True)
# per-flip out of sample
S = C[C.S_HP_LIN.notna()].copy(); S['per'] = np.where(S.entry.dt.year <= 2021, '2020-21', '2022+')
print('\nPER-FLIP OUT OF SAMPLE')
for per, g in S.groupby('per'):
    a = {k: roc_auc_score(g.green, g['S_' + k]) for k in ('HP_LIN', 'HP_HGB')}; ar = roc_auc_score(g.green, g.RATIO)
    gb = g.dropna(subset=['mfe_pct']); sp = {k: spearmanr(gb['S_' + k], gb.mfe_pct)[0] for k in ('BM_LIN', 'BM_HGB')}; sr = spearmanr(gb.RATIO, gb.mfe_pct)[0]
    print(f"  {per}: P(green) AUC  LIN {a['HP_LIN']:.3f}  HGB {a['HP_HGB']:.3f}  vs RATIO {ar:.3f} | big move Spearman  LIN {sp['BM_LIN']:+.3f}  HGB {sp['BM_HGB']:+.3f}  vs RATIO {sr:+.3f}")
    for k in ('HP_LIN', 'HP_HGB', 'BM_LIN', 'BM_HGB'):
        q = pd.qcut(g['S_' + k].rank(method='first'), 5, labels=False)
        print(f"     {k} quintiles (low->high): " + ' | '.join(f"win {(x.ret > 0).mean():.0%} ret {x.ret.mean():+.2%} MFE {x.mfe_pct.mean():+.1%} NEVER {x.NEVER.mean():.0%}" for _, x in g.groupby(q)))
# skip cuts: median of prior 3 months' scores, else the training window's in-sample median
for k in ('HP_LIN', 'HP_HGB'):
    cut = {}
    for mm in months:
        if mm < start: continue
        prev = C[(C.m >= mm - 3) & (C.m < mm)]['S_' + k].dropna(); cut[mm] = prev.median() if len(prev) >= 100 else CUT[(k, mm)]
    C['CUT_' + k] = C.m.map(cut).astype(float)
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(key, keep=None):
    Y = C.assign(K=key).loc[keep if keep is not None else C.index].sort_values(['entry', 'K', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; took = []
    for i, e, x, r in zip(Y.index, Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); took.append(i); dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), C.loc[took]
def fmt(nm, r, K):
    c = mstats(r); w = K.ret > 0
    return (f"  {nm:22s} n {len(K):4d} win {w.mean():.0%} avgW {K[w].ret.mean():+.2%} avgL {K[~w].ret.mean():+.2%} NEVER {K.NEVER.mean():.0%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} "
            f"maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3))
base, KB = book(C.RATIO); print('\nBOOKS (6 slots, vector exit; before 2020-08 every book = LIVE)'); print(fmt('LIVE (RATIO)', base, KB))
RES = {}
for k in ('HP_LIN', 'HP_HGB', 'BM_LIN', 'BM_HGB'):
    vs = [('RANK', C['S_' + k].fillna(C.RATIO), None), ('BLEND', ((C['P_' + k] + C.P_RATIO) / 2).fillna(C.RATIO), None)]
    if k.startswith('HP'): vs.append(('SKIP', C['S_' + k].fillna(C.RATIO), C.index[C['S_' + k].isna() | (C['S_' + k] >= C['CUT_' + k])]))
    for v, key, keep in vs:
        r, K = book(key, keep); ok, ne, p = verdict(r, base, bd); RES[k + ' ' + v] = (r, ok)
        print(fmt(k + ' ' + v, r, K) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)
C.to_pickle('/home/claude/data912/out/cand914.pkl')
