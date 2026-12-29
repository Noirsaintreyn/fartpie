"""914b (declared in IDEOLOGY before results): high-prob / big-move books with volatility-neutral targets and equal-risk sizing. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data912/out/cand914.pkl'); C['RM'] = C.ret / C.DATRP
X = ['OI4', 'H', 'ATRP15', 'DATRP', 'yz20', 'RVOL15', 'STR15', 'NEAR', 'FH0', 'FHK', 'h1f']
months = sorted(C.m.unique()); start = C.m.min() + 12
LIN = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)); HGB = lambda: HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=.05, min_samples_leaf=100, random_state=0)
MODELS = {'BMATR_LIN': ('mfe_atr', LIN), 'BMATR_HGB': ('mfe_atr', HGB), 'RM_LIN': ('RM', LIN), 'RM_HGB': ('RM', HGB)}
for k in MODELS: C['S_' + k] = np.nan; C['P_' + k] = np.nan
C['ERW'] = 1.0
for mm in months:
    if mm < start: continue
    ms = mm.to_timestamp(); W = C[(C.m >= mm - 12) & (C.m < mm) & (C.exit < ms)]; Q = C.m == mm; med = W[X].median(); Qx = C.loc[Q, X].fillna(med)
    C.loc[Q, 'ERW'] = (W.DATRP.median() / C.loc[Q, 'DATRP']).clip(.5, 2.0)
    for k, (yv, mk) in MODELS.items():
        Wb = W.dropna(subset=[yv]); y = Wb[yv].clip(Wb[yv].quantile(.01), Wb[yv].quantile(.99)); mdl = mk().fit(Wb[X].fillna(med), y)
        s_in = mdl.predict(W[X].fillna(med)); s = mdl.predict(Qx); C.loc[Q, 'S_' + k] = s; C.loc[Q, 'P_' + k] = np.searchsorted(np.sort(s_in), s) / len(s_in)
S = C[C.S_RM_LIN.notna()].copy(); S['per'] = np.where(S.entry.dt.year <= 2021, '2020-21', '2022+')
print('PER-FLIP OUT OF SAMPLE (Spearman score vs its own target; RATIO vs the same target)')
for per, g in S.groupby('per'):
    out = []
    for k, (yv, _) in MODELS.items():
        gg = g.dropna(subset=[yv]); out.append(f"{k} {spearmanr(gg['S_' + k], gg[yv])[0]:+.3f} (RATIO {spearmanr(gg.RATIO, gg[yv])[0]:+.3f})")
    print(f"  {per}: " + ' | '.join(out))
    for k in MODELS:
        q = pd.qcut(g['S_' + k].rank(method='first'), 5, labels=False)
        print(f"     {k:9s} quintiles: " + ' | '.join(f"win {(x.ret > 0).mean():.0%} ret {x.ret.mean():+.2%} R {x.RM.mean():+.2f} MFE {x.mfe_atr.mean():+.2f}A avgL {x[x.ret <= 0].ret.mean():+.2%}" for _, x in g.groupby(q)))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(key, w=None):
    Y = C.assign(K=key, W=1.0 if w is None else w).sort_values(['entry', 'K', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; took = []
    for i, e, x, r, ww in zip(Y.index, Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); took.append(i); dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), C.loc[took]
def fmt(nm, r, K):
    c = mstats(r); w = K.ret > 0
    return (f"  {nm:20s} n {len(K):4d} win {w.mean():.0%} avgW {K[w].ret.mean():+.2%} avgL {K[~w].ret.mean():+.2%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | "
            + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3))
base, KB = book(C.RATIO); print('\nBOOKS'); print(fmt('LIVE (RATIO)', base, KB))
def run(nm, key, w=None):
    r, K = book(key, w); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, K) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)
run('LIVE + ER', C.RATIO, C.ERW.values)
for k in MODELS:
    run(k + ' RANK', C['S_' + k].fillna(C.RATIO)); run(k + ' BLEND', ((C['P_' + k] + C.P_RATIO) / 2).fillna(C.RATIO)); run(k + ' RANK+ER', C['S_' + k].fillna(C.RATIO), C.ERW.values)
C.to_pickle('/home/claude/data912/out/cand914b.pkl')
