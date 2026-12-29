"""914c (declared in IDEOLOGY before results): 914 / 914b re-run without the 4 bad-print candidates, plus volatility skew and options reads. Run from the repo root."""
import sys, glob, numpy as np, pandas as pd, warnings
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
C = pd.read_pickle('/home/claude/data912/out/cand914b.pkl'); bad = np.load('/home/claude/data912/out/bad914.npy'); C = C[~bad].reset_index(drop=True)
print(f"candidates {len(C)} (4 bad prints dropped)")
SEED = '/home/claude/wt_main/live_data/opt_feat_seed/'
def pct(x):
    return x.rolling(252, min_periods=60).apply(lambda w: (w <= w[-1]).mean(), raw=True)
OPT = {}
for f in glob.glob(SEED + '*.csv'):
    q = pd.read_csv(f, parse_dates=['date']).set_index('date').sort_index(); o = pd.DataFrame(index=q.index)
    o['SKWP'] = pct(q['skew']); o['DSKWP'] = pct(q['skew'].diff(5)); o['PCVP'] = pct(q.pc_vol.clip(upper=20)); o['CHMP'] = pct(q.charm)
    OPT[f.split('/')[-1][:-4]] = o.shift(1)   # prior close
for c in ('SKWP', 'DSKWP', 'PCVP', 'CHMP'): C[c] = np.nan
day = C.entry.dt.normalize()
for tk, g in C.groupby('tk'):
    if tk not in OPT: continue
    o = OPT[tk]; i = o.index.searchsorted(day[g.index].values, side='right') - 1
    for c in ('SKWP', 'DSKWP', 'PCVP', 'CHMP'): C.loc[g.index, c] = np.where(i >= 0, o[c].values[np.clip(i, 0, None)], np.nan)
C['SKK'] = C.SKWP.notna().astype(float); C['PCK'] = C.PCVP.notna().astype(float)
print('coverage: ' + ' '.join(f"{c} {C[c].notna().mean():.0%}" for c in ('SKWP', 'DSKWP', 'PCVP', 'CHMP')))
for c in ('SKWP', 'DSKWP', 'PCVP', 'CHMP'): C[c + 'f'] = C[c].fillna(.5)
XB = ['OI4', 'H', 'ATRP15', 'DATRP', 'yz20', 'RVOL15', 'STR15', 'NEAR', 'FH0', 'FHK', 'h1f']; XS = XB + ['SKWPf', 'DSKWPf', 'PCVPf', 'CHMPf', 'SKK', 'PCK']
months = sorted(C.m.unique()); start = C.m.min() + 12
LC = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)); GC = lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=3, learning_rate=.05, min_samples_leaf=100, random_state=0)
LR = lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)); GR = lambda: HistGradientBoostingRegressor(max_iter=200, max_depth=3, learning_rate=.05, min_samples_leaf=100, random_state=0)
MODELS = {}
for sfx, X in (('', XB), ('_SK', XS)):
    MODELS['HP_LIN' + sfx] = ('green', LC, X, 'clf'); MODELS['HP_HGB' + sfx] = ('green', GC, X, 'clf'); MODELS['BM_LIN' + sfx] = ('mfe_pct', LR, X, 'reg'); MODELS['BM_HGB' + sfx] = ('mfe_pct', GR, X, 'reg')
    MODELS['BMATR_LIN' + sfx] = ('mfe_atr', LR, X, 'reg'); MODELS['BMATR_HGB' + sfx] = ('mfe_atr', GR, X, 'reg'); MODELS['RM_LIN' + sfx] = ('RM', LR, X, 'reg'); MODELS['RM_HGB' + sfx] = ('RM', GR, X, 'reg')
NEW = {}; PR = pd.Series(np.nan, index=C.index); ERW = pd.Series(1.0, index=C.index); CUT = {}
for mm in months:
    Q = C.m == mm; Wr = C[(C.m >= mm - 12) & (C.m < mm)]
    if len(Wr) >= 100: PR[Q] = np.searchsorted(np.sort(Wr.RATIO.values), C.loc[Q, 'RATIO'].values) / len(Wr)
    if mm < start: continue
    ms = mm.to_timestamp(); W = C[(C.m >= mm - 12) & (C.m < mm) & (C.exit < ms)]; ERW[Q] = (W.DATRP.median() / C.loc[Q, 'DATRP']).clip(.5, 2.0)
    for k, (yv, mk, X, kind) in MODELS.items():
        med = W[X].median(); Wx = W[X].fillna(med); Qx = C.loc[Q, X].fillna(med)
        if kind == 'clf':
            mdl = mk().fit(Wx, W[yv]); s_in = mdl.predict_proba(Wx)[:, 1]; s = mdl.predict_proba(Qx)[:, 1]
        else:
            Wb = W.dropna(subset=[yv]); y = Wb[yv].clip(Wb[yv].quantile(.01), Wb[yv].quantile(.99)); mdl = mk().fit(Wb[X].fillna(med), y); s_in = mdl.predict(Wx); s = mdl.predict(Qx)
        NEW.setdefault('S_' + k, pd.Series(np.nan, index=C.index)); NEW.setdefault('P_' + k, pd.Series(np.nan, index=C.index))
        NEW['S_' + k][Q] = s; NEW['P_' + k][Q] = np.searchsorted(np.sort(s_in), s) / len(s_in); CUT[(k, mm)] = np.median(s_in)
C = pd.concat([C.drop(columns=[c for c in C.columns if c.startswith(('S_', 'P_'))]), pd.DataFrame(NEW)], axis=1); C['P_RATIO'] = PR; C['ERW'] = ERW
S = C[C.S_HP_LIN.notna()].copy(); S['per'] = np.where(S.entry.dt.year <= 2021, '2020-21', '2022+')
print('\nPER-FLIP OUT OF SAMPLE (base -> with skew/options): AUC for HP, Spearman vs own target for the rest; RATIO in brackets')
for per, g in S.groupby('per'):
    out = []
    for k in ('HP_LIN', 'HP_HGB', 'BM_LIN', 'BMATR_LIN', 'BMATR_HGB', 'RM_LIN'):
        yv = MODELS[k][0]; gg = g.dropna(subset=[yv])
        f = (lambda s: roc_auc_score(gg[yv], s)) if k.startswith('HP') else (lambda s: spearmanr(s, gg[yv])[0])
        out.append(f"{k} {f(gg['S_' + k]):.3f}->{f(gg['S_' + k + '_SK']):.3f} [{f(gg.RATIO):.3f}]")
    print(f"  {per}: " + ' | '.join(out))
print('\nSKEW / OPTIONS READS per flip (top vs bottom third of own-history percentile; skew-covered flips): ret | win | NEVER | MFE ATR')
for c in ('SKWP', 'DSKWP', 'PCVP', 'CHMP'):
    g = C.dropna(subset=[c]); hi, lo = g[g[c] >= 2 / 3], g[g[c] <= 1 / 3]
    print(f"  {c:6s} n {len(g)}: top {hi.ret.mean():+.2%} | {(hi.ret > 0).mean():.0%} | {hi.NEVER.mean():.0%} | {hi.mfe_atr.mean():+.2f}  vs bottom {lo.ret.mean():+.2%} | {(lo.ret > 0).mean():.0%} | {lo.NEVER.mean():.0%} | {lo.mfe_atr.mean():+.2f}")
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(key, w=None, keep=None):
    Y = C.assign(K=key, W=1.0 if w is None else w); Y = Y.loc[keep] if keep is not None else Y
    Y = Y.sort_values(['entry', 'K', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; took = []
    for i, e, x, r, ww in zip(Y.index, Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); took.append(i); dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), C.loc[took]
base, KB = book(C.RATIO); cb = mstats(base)
def show(nm, key, w=None, keep=None):
    r, K = book(key, w, keep); c = mstats(r); ok, ne, p = verdict(r, base, bd); wk = K.ret > 0
    rey = c[0] > cb[0] and c[1] >= cb[1] and c[2] >= cb[2]
    print(f"  {nm:20s} n {len(K):4d} win {wk.mean():.0%} avgL {K[~wk].ret.mean():+.2%} | CAGR {c[1]:+.1%} Sh {c[0]:.2f} DD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
          + f" | 740 {ne}/3 P {p:.0%} {'PASS' if ok else 'fail'} | whole-book {'BETTER' if rey else 'no'}", flush=True)
print('\nBOOKS (clean)'); c = cb; print(f"  {'LIVE (RATIO)':20s} n {len(KB):4d} | CAGR {c[1]:+.1%} Sh {c[0]:.2f} DD {c[2]:.1%} | " + ' '.join(f"{e} {ec(base, a, b):+.1%}" for e, (a, b) in E3))
rng = np.random.default_rng(0); rr = np.array([mstats(book(pd.Series(rng.random(len(C)), index=C.index))[0])[1] for _ in range(30)])
print(f"  RANDOM same-bar order, 30 seeds: CAGR median {np.median(rr):+.1%}, 5-95% {np.percentile(rr, 5):+.1%} to {np.percentile(rr, 95):+.1%}, max {rr.max():+.1%}")
R6 = (C.P_RATIO + C.SKWPf).fillna(C.RATIO); show('R6 ratio+put skew', R6); show('LIVE + ER', C.RATIO, C.ERW.values)
for sfx in ('', '_SK'):
    print(f"  -- models {'with skew/options' if sfx else 'base (914 / 914b re-run clean)'}")
    for k in ('HP_LIN', 'HP_HGB', 'BM_LIN', 'BM_HGB', 'BMATR_LIN', 'BMATR_HGB', 'RM_LIN', 'RM_HGB'):
        kk = k + sfx; s = C['S_' + kk]
        show(kk + ' RANK', s.fillna(C.RATIO)); show(kk + ' BLEND', ((C['P_' + kk] + C.P_RATIO) / 2).fillna(C.RATIO))
        if sfx: show(kk + ' R6+', ((C['P_' + kk] + C.P_RATIO + C.SKWPf) / 3).fillna(C.RATIO))
        elif k.startswith('HP'):
            cut = {}
            for mm in months:
                if mm < start: continue
                prev = s[(C.m >= mm - 3) & (C.m < mm)].dropna(); cut[mm] = prev.median() if len(prev) >= 100 else CUT[(kk, mm)]
            ct = C.m.map(cut).astype(float); show(kk + ' SKIP', s.fillna(C.RATIO), keep=C.index[s.isna() | (s >= ct)])
        elif k.startswith(('BMATR', 'RM')): show(kk + ' RANK+ER', s.fillna(C.RATIO), C.ERW.values)
C.to_pickle('/home/claude/data912/out/cand914c.pkl')
