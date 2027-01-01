"""964b (declared in IDEOLOGY before results): multi-timeframe tree with a full-feature noise twin; judged on XRF and return."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.tree import DecisionTreeRegressor, export_text
E = pd.read_pickle('/home/claude/data938/m963.pkl'); E['yr'] = E.t.dt.year; E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26']); E['ALIGN'] = E.ema100_4h > 0
FEATS = [c for c in E.columns if c.startswith(('rg_', 'dl_', 'since_', 'ema100_', 'ema200_', 'tag_'))] + ['stop_atr', 'flipbar', 'atrp', 'tod', 'mom12']
R_ = E[E.src == 'real'].copy(); N_ = E[E.src == 'null']
print(f"964b MULTI-TIMEFRAME TREE, full noise twin: {len(R_):,} real / {len(N_):,} noise 5m long flips, {len(FEATS)} features. XRF = R - E_noise(R | all features).")
for x in ('X1', 'X2'):
    R_[f'R_{x}'] = R_[f'R_{x}'].clip(-10, 10); y_null = N_[f'R_{x}'].clip(-10, 10)
    tw = HGBR(max_depth=4, learning_rate=.05, max_iter=400, min_samples_leaf=200, random_state=0).fit(N_[FEATS], y_null)
    R_[f'XRF_{x}'] = R_[f'R_{x}'] - tw.predict(R_[FEATS]); tr = R_[R_.half == 'train']
    print(f"\n  == exit {x}. Mean XRF all flips: train {tr[f'XRF_{x}'].mean():+.2f}, test {R_[R_.half == 'test'][f'XRF_{x}'].mean():+.2f}; ALIGN: train {tr[tr.ALIGN][f'XRF_{x}'].mean():+.2f}, test {R_[(R_.half == 'test') & R_.ALIGN][f'XRF_{x}'].mean():+.2f}")
    dt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=0).fit(tr[FEATS].fillna(-99), tr[f'XRF_{x}'])
    print('  depth-3 tree (leaf = mean XRF):\n     ' + export_text(dt, feature_names=FEATS, decimals=2).replace('\n', '\n     '))
    hg = HGBR(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0).fit(tr[FEATS], tr[f'XRF_{x}'])
    for nm, ptr, pall in (('decision tree', dt.predict(tr[FEATS].fillna(-99)), dt.predict(R_[FEATS].fillna(-99))), ('boosting', hg.predict(tr[FEATS]), hg.predict(R_[FEATS]))):
        cut = np.quantile(ptr, .8); R_['top'] = pall >= cut; ok = True; cells = []
        for hf in ('train', 'test'):
            g = R_[R_.half == hf]; tp, al = g[g.top], g[g.ALIGN]
            ok &= tp[f'XRF_{x}'].mean() > al[f'XRF_{x}'].mean() and tp[f'ret_{x}'].mean() > al[f'ret_{x}'].mean()
            cells.append(f"{hf}: top n {len(tp)} win {(tp[f'ret_{x}'] > 0).mean():.0%} XRF {tp[f'XRF_{x}'].mean():+.2f} ret {tp[f'ret_{x}'].mean():+.2%} worst5% {tp[f'ret_{x}'].quantile(.05):+.1%} hold {(tp[f'hold_{x}'] / 78).median():.1f}d"
                         f" | ALIGN XRF {al[f'XRF_{x}'].mean():+.2f} ret {al[f'ret_{x}'].mean():+.2%} | all ret {g[f'ret_{x}'].mean():+.2%}")
        ne = 0; es = []
        for e, g in R_.groupby('era', observed=True):
            tp, al = g[g.top], g[g.ALIGN]
            if len(tp) < 30: continue
            q = tp[f'XRF_{x}'].mean() > al[f'XRF_{x}'].mean() and tp[f'ret_{x}'].mean() > al[f'ret_{x}'].mean(); ne += q; es.append(f"{e} {tp[f'ret_{x}'].mean():+.2%} vs {al[f'ret_{x}'].mean():+.2%}")
        print(f"     {nm:13s} " + ' || '.join(cells) + f"\n                   eras (top ret vs ALIGN ret) {ne}/{len(es)}: " + ' ; '.join(es) + f" -> {'PASS' if ok and ne >= 4 else 'fail'}")
    te = R_[R_.half == 'test']; imp = pd.Series(np.abs(np.corrcoef(np.c_[te[FEATS].fillna(0).values, hg.predict(te[FEATS])].T)[-1, :-1]), index=FEATS).sort_values(ascending=False)
    print('     features most tied to the boosting score (|corr| in test): ' + ', '.join(f"{k} {v:.2f}" for k, v in imp.head(8).items()))
