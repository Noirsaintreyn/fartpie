"""963 / 964 report (declared in IDEOLOGY before results). Reads m963.pkl."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.tree import DecisionTreeRegressor, export_text
E = pd.read_pickle('/home/claude/data938/m963.pkl'); E['yr'] = E.t.dt.year; E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26']); XS = ['X1', 'X2', 'X3', 'X4']
for x in XS: E[f'R_{x}'] = E[f'R_{x}'].clip(-10, 10)
E['ALIGN'] = E.ema100_4h > 0
def wt(a, b): a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt(a.var() / len(a) + b.var() / len(b)) if len(a) > 2 and len(b) > 2 else np.nan
NAMES = {'X1': 'LAD-4h (4h close)', 'X2': 'LAD-4h FAST (5m close < 4h line)', 'X3': 'LAD-1h (1h vector)', 'X4': '4h target + 1h-line stop'}
print(f"963 STOP-OUT VARIANTS: 5m long flips, {E.tk.nunique()} stocks, LSE 5m 2018-2026. Real vs mirror noise (4 seeds).")
print('cells per half (train / test): real-minus-noise R | mean return | worst 5% trade | median MAE | median hold days (78 5m bars = 1 day)')
res = {}
for grp, G in (('ALL longs', E), ('ALIGN (above 4h EMA100)', E[E.ALIGN])):
    print(f'\n  == {grp}')
    for x in XS:
        cells = []; v = {}
        for hf in ('train', 'test'):
            a, b = G[(G.src == 'real') & (G.half == hf)], G[(G.src == 'null') & (G.half == hf)]
            d = a[f'R_{x}'].mean() - b[f'R_{x}'].mean(); t = wt(a[f'R_{x}'], b[f'R_{x}']); w5 = a[f'ret_{x}'].quantile(.05); mae = a[f'mae_{x}'].median(); rt = a[f'ret_{x}'].mean()
            v[hf] = dict(d=d, t=t, w5=w5, mae=mae, rt=rt); cells.append(f"{d:+.2f} (t {t:+.1f}) | {rt:+.2%} | {w5:+.1%} | {mae:+.1%} | {(a[f'hold_{x}'] / 78).median():.1f}d")
        res[(grp, x)] = v; print(f"     {NAMES[x]:34s} " + ' || '.join(cells))
    for x in ('X2', 'X3', 'X4'):
        v, b1 = res[(grp, x)], res[(grp, 'X1')]
        ok = all(v[h]['w5'] > b1[h]['w5'] and v[h]['mae'] > b1[h]['mae'] and v[h]['d'] > 0 and v[h]['t'] >= 3 and v[h]['rt'] >= .7 * b1[h]['rt'] for h in ('train', 'test'))
        print(f"     -> {x} vs X1: {'PASS' if ok else 'fail'}  (worst5% {v['test']['w5']:+.1%} vs {b1['test']['w5']:+.1%} test; return {v['test']['rt']:+.2%} vs {b1['test']['rt']:+.2%} test)")
# ---- 964 multi-timeframe tree
R_ = E[E.src == 'real'].copy(); N_ = E[E.src == 'null']; GEO = ['stop_atr', 'flipbar', 'atrp', 'tod']
FEATS = [c for c in E.columns if c.startswith(('rg_', 'dl_', 'since_', 'ema100_', 'ema200_', 'tag_'))] + GEO + ['mom12']
winners = ['X1'] + [x for x in ('X2', 'X3', 'X4') if all(res[('ALL longs', x)][h]['w5'] > res[('ALL longs', 'X1')][h]['w5'] and res[('ALL longs', x)][h]['mae'] > res[('ALL longs', 'X1')][h]['mae'] and res[('ALL longs', x)][h]['d'] > 0 and res[('ALL longs', x)][h]['t'] >= 3 and res[('ALL longs', x)][h]['rt'] >= .7 * res[('ALL longs', 'X1')][h]['rt'] for h in ('train', 'test'))][:1]
print(f"\n964 MULTI-TIMEFRAME TREE: {len(R_):,} real 5m long flips, {len(FEATS)} features (15m / 1h / 4h / D / W vector states, EMA distances, zone tags, geometry, momentum). Target = XR under " + ', '.join(winners))
for x in winners:
    tw = HGBR(max_depth=3, learning_rate=.05, max_iter=300, min_samples_leaf=200, random_state=0).fit(N_[GEO], N_[f'R_{x}'])
    R_[f'XR_{x}'] = R_[f'R_{x}'] - tw.predict(R_[GEO]); tr = R_[R_.half == 'train']; te = R_[R_.half == 'test']
    dt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=0).fit(tr[FEATS].fillna(-99), tr[f'XR_{x}'])
    print(f'\n  -- exit {x}: depth-3 decision tree (fit 2019-21; leaf value = mean XR in R):'); print('     ' + export_text(dt, feature_names=FEATS, decimals=2).replace('\n', '\n     '))
    hg = HGBR(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0).fit(tr[FEATS], tr[f'XR_{x}'])
    for nm, pred_tr, pred_all in (('decision tree', dt.predict(tr[FEATS].fillna(-99)), dt.predict(R_[FEATS].fillna(-99))), ('boosting', hg.predict(tr[FEATS]), hg.predict(R_[FEATS]))):
        cut = np.quantile(pred_tr, .8); R_['top'] = pred_all >= cut; ok = True; cells = []
        for hf in ('train', 'test'):
            g = R_[R_.half == hf]; tp, al = g[g.top], g[g.ALIGN]
            ok &= tp[f'XR_{x}'].mean() > al[f'XR_{x}'].mean() and tp[f'R_{x}'].mean() > al[f'R_{x}'].mean()
            cells.append(f"{hf}: top n {len(tp)} win {(tp[f'R_{x}'] > 0).mean():.0%} R {tp[f'R_{x}'].mean():+.2f} XR {tp[f'XR_{x}'].mean():+.2f} ret {tp[f'ret_{x}'].mean():+.2%} | ALIGN n {len(al)} R {al[f'R_{x}'].mean():+.2f} XR {al[f'XR_{x}'].mean():+.2f} ret {al[f'ret_{x}'].mean():+.2%} | all XR {g[f'XR_{x}'].mean():+.2f}")
        ne = 0; es = []
        for e, g in R_.groupby('era', observed=True):
            tp, al = g[g.top], g[g.ALIGN]
            if len(tp) < 30: continue
            q = tp[f'XR_{x}'].mean() > al[f'XR_{x}'].mean() and tp[f'R_{x}'].mean() > al[f'R_{x}'].mean(); ne += q; es.append(f"{e} {tp[f'XR_{x}'].mean():+.2f} vs {al[f'XR_{x}'].mean():+.2f}")
        p = ok and ne >= 4
        print(f"     {nm:13s} " + ' || '.join(cells) + f"\n                   eras (top XR vs ALIGN XR) {ne}/{len(es)}: " + ' ; '.join(es) + f" -> {'PASS' if p else 'fail'}")
    imp = pd.Series(np.abs(np.corrcoef(np.c_[te[FEATS].fillna(0).values, hg.predict(te[FEATS])].T)[-1, :-1]), index=FEATS).sort_values(ascending=False)
    print('     features most tied to the boosting score (|corr| in test): ' + ', '.join(f"{k} {v:.2f}" for k, v in imp.head(8).items()))
