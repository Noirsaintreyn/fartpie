"""965 (declared in IDEOLOGY before results): the FULL multi-timeframe tree - 15m, 1h, 4h, D, W together.
(a) TF-state map, (b) cascade tree W->D->4h->1h->15m, (c) free deeper trees + ablation, (d) add-on inside the 964c rule, (e) rolling refit."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from sklearn.tree import DecisionTreeRegressor, export_text
CACHE = '/home/claude/data938/xrf965.pkl'
TF = {'15m': ['rg_15m', 'dl_15m', 'since_15m'],
      '1h': ['rg_1h', 'dl_1h', 'since_1h', 'ema100_1h', 'ema200_1h', 'tag_1h'],
      '4h': ['rg_4h', 'dl_4h', 'since_4h', 'ema100_4h', 'ema200_4h', 'tag_4h'],
      'D': ['rg_D', 'dl_D', 'since_D', 'ema100_D', 'ema200_D', 'tag_D'],
      'W': ['rg_W', 'dl_W', 'since_W', 'tag_W']}
BASE = ['stop_atr', 'flipbar', 'atrp', 'tod', 'mom12']; FEATS = sum(TF.values(), []) + BASE; TFS = list(TF)
if os.path.exists(CACHE): R_ = pd.read_pickle(CACHE)
else:
    E = pd.read_pickle('/home/claude/data938/m963.pkl'); R_ = E[E.src == 'real'].copy(); N_ = E[E.src == 'null']
    for x in ('X1', 'X2'):
        R_[f'R_{x}'] = R_[f'R_{x}'].clip(-10, 10)
        tw = HGBR(max_depth=4, learning_rate=.05, max_iter=400, min_samples_leaf=200, random_state=0).fit(N_[FEATS], N_[f'R_{x}'].clip(-10, 10))
        R_[f'XRF_{x}'] = R_[f'R_{x}'] - tw.predict(R_[FEATS])
    R_.to_pickle(CACHE)
R_['yr'] = R_.t.dt.year; R_['half'] = np.where(R_.yr.between(2019, 2021), 'train', 'test')
R_['era'] = pd.cut(R_.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
R_['ALIGN'] = R_.ema100_4h > 0; R_['RULE'] = (R_.dl_4h > .34) & (R_.since_D > 3.38) & (R_.since_D <= 4.48)
R_['nbull'] = sum((R_[f'rg_{k}'] == 1).astype(int) for k in TFS); R_['ALL5'] = R_.nbull == 5
TR, TE = R_.half == 'train', R_.half == 'test'; X = R_[FEATS].fillna(-99)

def st(g, x):
    if len(g) == 0: return 'n 0'
    return (f"n {len(g):6d} win {(g[f'ret_{x}'] > 0).mean():4.0%} ret {g[f'ret_{x}'].mean():+6.2%} XRF {g[f'XRF_{x}'].mean():+5.2f} "
            f"worst5% {g[f'ret_{x}'].quantile(.05):+5.1%} hold {(g[f'hold_{x}'] / 78).median():4.1f}d")
def judge(top, x, label, bench='ALIGN', extra_rule=False):
    """964b bar: top beats bench on XRF and return in both halves and >= 4/5 eras."""
    ok = True; out = []
    for hf in ('train', 'test'):
        g = R_[R_.half == hf]; tp, bm = g[top[R_.half == hf]], g[g[bench]]
        ok &= tp[f'XRF_{x}'].mean() > bm[f'XRF_{x}'].mean() and tp[f'ret_{x}'].mean() > bm[f'ret_{x}'].mean()
        out.append(f"      {hf:5s} top   {st(tp, x)}\n      {hf:5s} {bench:5s} {st(bm, x)}")
    ne = 0; es = []
    for e, g in R_.groupby('era', observed=True):
        tp, bm = g[top[g.index]], g[g[bench]]
        if len(tp) < 30: es.append(f"{e} n<30"); continue
        q = tp[f'XRF_{x}'].mean() > bm[f'XRF_{x}'].mean() and tp[f'ret_{x}'].mean() > bm[f'ret_{x}'].mean(); ne += q
        es.append(f"{e} {(tp[f'ret_{x}'] > 0).mean():.0%}/{tp[f'ret_{x}'].mean():+.2%} vs {(bm[f'ret_{x}'] > 0).mean():.0%}/{bm[f'ret_{x}'].mean():+.2%}")
    rule_te = R_[TE & R_.RULE][f'ret_{x}'].mean(); top_te = R_[TE & top][f'ret_{x}'].mean(); beats_rule = top_te > rule_te
    verdict = ok and ne >= 4 and (beats_rule if extra_rule else True)
    print(f"    {label}: top share train {top[TR].mean():.0%} / test {top[TE].mean():.0%}\n" + '\n'.join(out) +
          f"\n      eras (win/ret top vs {bench}) {ne}/5: " + ' ; '.join(es) +
          (f"\n      vs 964c rule, test return: {top_te:+.2%} vs {rule_te:+.2%} -> {'beats' if beats_rule else 'does not beat'} the rule" if extra_rule else '') +
          f"\n      -> {'PASS' if verdict else 'fail'}")
    return verdict

# ---------------- (a) TF-state map ----------------
print(f"965 FULL MULTI-TIMEFRAME TREE: {len(R_):,} real 5m long flips on 57 stocks; train 2019-21 ({TR.sum():,}), test 2018 + 2022+ ({TE.sum():,}). XRF = R minus the full-feature noise twin.")
print("\n(a) TF-STATE MAP")
for x in ('X1', 'X2'):
    print(f"\n  == exit {x}: the 32 regime combos (+ bull, - bear; order 15m 1h 4h D W), test n >= 300, sorted by test win then return")
    R_['combo'] = [' '.join(('+' if v == 1 else '-') for v in row) for row in R_[[f'rg_{k}' for k in TFS]].values]
    rows = []
    for c, g in R_.groupby('combo'):
        te, tr = g[g.half == 'test'], g[g.half == 'train']
        if len(te) < 300: continue
        rows.append((c, len(tr), (tr[f'ret_{x}'] > 0).mean(), tr[f'ret_{x}'].mean(), tr[f'XRF_{x}'].mean(), len(te), (te[f'ret_{x}'] > 0).mean(), te[f'ret_{x}'].mean(), te[f'XRF_{x}'].mean(), te[f'ret_{x}'].quantile(.05)))
    T = pd.DataFrame(rows, columns=['combo', 'n_tr', 'win_tr', 'ret_tr', 'xrf_tr', 'n_te', 'win_te', 'ret_te', 'xrf_te', 'w5_te']).sort_values(['win_te', 'ret_te'], ascending=False)
    for r in T.itertuples():
        print(f"    {r.combo}   train n {r.n_tr:5d} win {r.win_tr:4.0%} ret {r.ret_tr:+6.2%} XRF {r.xrf_tr:+5.2f} | test n {r.n_te:5d} win {r.win_te:4.0%} ret {r.ret_te:+6.2%} XRF {r.xrf_te:+5.2f} worst5% {r.w5_te:+5.1%}")
    print(f"  -- bull count (how many of 15m/1h/4h/D/W are bull), exit {x}")
    for k in range(6):
        print(f"    {k} bull | train {st(R_[TR & (R_.nbull == k)], x)} | test {st(R_[TE & (R_.nbull == k)], x)}")
    from scipy.stats import spearmanr
    for hf in ('train', 'test'):
        m = R_[R_.half == hf].groupby('nbull')[[f'ret_{x}', f'XRF_{x}']].mean()
        print(f"    {hf}: Spearman(bull count, mean return) {spearmanr(m.index, m[f'ret_{x}'])[0]:+.2f}, (bull count, mean XRF) {spearmanr(m.index, m[f'XRF_{x}'])[0]:+.2f}")
    print(f"  -- pairwise, test half, exit {x}: mean return per trade when BOTH are bull (diagonal = that one alone). All test flips: {R_[TE][f'ret_{x}'].mean():+.2%}")
    print('          ' + ''.join(f"{k:>9s}" for k in TFS))
    for a in TFS:
        print(f"    {a:>5s} " + ''.join(f"{R_[TE & (R_[f'rg_{a}'] == 1) & (R_[f'rg_{b}'] == 1)][f'ret_{x}'].mean():+9.2%}" for b in TFS))
    print(f"     same grid, win rate:")
    for a in TFS:
        print(f"    {a:>5s} " + ''.join(f"{(R_[TE & (R_[f'rg_{a}'] == 1) & (R_[f'rg_{b}'] == 1)][f'ret_{x}'] > 0).mean():9.0%}" for b in TFS))
    print(f"  -- declared check: ALL5 (every timeframe bull) vs ALIGN, exit {x}")
    judge(R_.ALL5, x, 'ALL5')
print("\n  correlation among the five regimes (all real flips; 1 = always agree):")
C = R_[[f'rg_{k}' for k in TFS]].corr(); C.index = C.columns = TFS; print('    ' + C.round(2).to_string().replace('\n', '\n    '))

# ---------------- (b) cascade tree ----------------
def fit_cascade(df, y, levels, min_leaf=500):
    if not levels: return {'leaf': float(y.mean()), 'n': len(y)}
    cols = TF[levels[0]]; st1 = DecisionTreeRegressor(max_depth=1, min_samples_leaf=min_leaf, random_state=0).fit(df[cols], y)
    if st1.tree_.node_count == 1: return {'skip': levels[0], 'child': fit_cascade(df, y, levels[1:], min_leaf)}
    f, thr = cols[st1.tree_.feature[0]], st1.tree_.threshold[0]; L = df[f] <= thr
    return {'feat': f, 'thr': thr, 'left': fit_cascade(df[L], y[L], levels[1:], min_leaf), 'right': fit_cascade(df[~L], y[~L], levels[1:], min_leaf)}
def pred_cascade(node, df):
    if 'leaf' in node: return pd.Series(node['leaf'], index=df.index)
    if 'skip' in node: return pred_cascade(node['child'], df)
    L = df[node['feat']] <= node['thr']; return pd.concat([pred_cascade(node['left'], df[L]), pred_cascade(node['right'], df[~L])]).reindex(df.index)
def leaves(node, path=()):
    if 'leaf' in node: yield path, node['leaf'], node['n']; return
    if 'skip' in node: yield from leaves(node['child'], path); return
    yield from leaves(node['left'], path + (f"{node['feat']} <= {node['thr']:.2f}",)); yield from leaves(node['right'], path + (f"{node['feat']} > {node['thr']:.2f}",))
CASC = {}
print("\n(b) CASCADE TREE: forced top-down W -> D -> 4h -> 1h -> 15m (each level splits on its own timeframe only), fit on 2019-21 XRF")
for x in ('X1', 'X2'):
    tree = fit_cascade(X[TR], R_.loc[TR, f'XRF_{x}'], ['W', 'D', '4h', '1h', '15m']); CASC[x] = tree
    p_all = pred_cascade(tree, X); cut = np.quantile(p_all[TR], .8); top = p_all >= cut; R_[f'casc_{x}'] = p_all
    lv = sorted(leaves(tree), key=lambda z: -z[1])
    print(f"\n  == exit {x}: {len(lv)} leaves. Best 6 leaves by training XRF (path, train XRF, train n), then their test numbers:")
    for path, v, n in lv[:6]:
        m = pd.Series(True, index=R_.index)
        for cnd in path:
            f, op, t = cnd.split(' '); m &= (X[f] <= float(t)) if op == '<=' else (X[f] > float(t))
        print(f"    {' & '.join(path)}\n       train XRF {v:+.2f} n {n} | test {st(R_[TE & m], x)}")
    judge(top, x, f'cascade top fifth, exit {x}', extra_rule=True)

# ---------------- (c) free trees + ablation ----------------
print("\n(c) FREE TREES (all features) + ABLATION")
def top_of(pred_tr, pred_all): return pd.Series(pred_all >= np.quantile(pred_tr, .8), index=R_.index)
for x in ('X1', 'X2'):
    y = R_.loc[TR, f'XRF_{x}']; print(f"\n  == exit {x}")
    for d in (4, 5):
        dt = DecisionTreeRegressor(max_depth=d, min_samples_leaf=500, random_state=0).fit(X[TR], y)
        used = sorted({FEATS[i] for i in dt.tree_.feature if i >= 0}); print(f"    depth-{d} tree splits on: {', '.join(used)}")
        judge(top_of(dt.predict(X[TR]), dt.predict(X)), x, f'depth-{d} tree top fifth', extra_rule=True)
    print(f"    ABLATION, test top fifth (win / return / XRF); ALIGN test: {st(R_[TE & R_.ALIGN], x)}")
    sets = [('all timeframes', FEATS)] + [(f'drop {k}', [f for f in FEATS if f not in TF[k]]) for k in TFS] + [(f'only {k} (+5m geometry)', TF[k] + BASE) for k in TFS]
    for nm, cols in sets:
        dt = DecisionTreeRegressor(max_depth=3, min_samples_leaf=500, random_state=0).fit(X.loc[TR, cols], y)
        hg = HGBR(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0).fit(R_.loc[TR, cols], y)
        cells = []
        for mn, ptr, pall in (('tree', dt.predict(X.loc[TR, cols]), dt.predict(X[cols])), ('boost', hg.predict(R_.loc[TR, cols]), hg.predict(R_[cols]))):
            g = R_[TE & top_of(ptr, pall)]; cells.append(f"{mn} win {(g[f'ret_{x}'] > 0).mean():.0%} ret {g[f'ret_{x}'].mean():+.2%} XRF {g[f'XRF_{x}'].mean():+.2f}")
        print(f"      {nm:26s} " + ' | '.join(cells))

# ---------------- (d) add-on inside the 964c rule ----------------
print("\n(d) ADD-ON: inside the 964c rule's trades, a depth-2 tree on 15m / 1h / W features only (fit 2019-21)")
ADD = TF['15m'] + TF['1h'] + TF['W']
for x in ('X1', 'X2'):
    m = TR & R_.RULE; dt = DecisionTreeRegressor(max_depth=2, min_samples_leaf=500, random_state=0).fit(X.loc[m, ADD], R_.loc[m, f'XRF_{x}'])
    print(f"\n  == exit {x}\n     " + export_text(dt, feature_names=ADD, decimals=2).replace('\n', '\n     '))
    lf = dt.apply(X[ADD]); best = pd.Series(dt.tree_.value[:, 0, 0], index=range(dt.tree_.node_count))[np.unique(dt.apply(X.loc[m, ADD]))].idxmax()
    sub = R_.RULE & (lf == best); ok = True; es = []; ne = 0
    for hf in ('train', 'test'):
        a, b = R_[(R_.half == hf) & sub], R_[(R_.half == hf) & R_.RULE]
        ok &= (a[f'ret_{x}'] > 0).mean() > (b[f'ret_{x}'] > 0).mean() and a[f'ret_{x}'].mean() > b[f'ret_{x}'].mean()
        print(f"     {hf:5s} best leaf {st(a, x)}\n     {hf:5s} rule      {st(b, x)}")
    for e, g in R_.groupby('era', observed=True):
        a, b = g[sub[g.index]], g[g.RULE]
        q = len(a) >= 30 and (a[f'ret_{x}'] > 0).mean() > (b[f'ret_{x}'] > 0).mean() and a[f'ret_{x}'].mean() > b[f'ret_{x}'].mean(); ne += q
        es.append(f"{e} {(a[f'ret_{x}'] > 0).mean():.0%}/{a[f'ret_{x}'].mean():+.2%} vs {(b[f'ret_{x}'] > 0).mean():.0%}/{b[f'ret_{x}'].mean():+.2%}")
    print(f"     eras (win/ret leaf vs rule) {ne}/5: " + ' ; '.join(es) + f" -> {'PASS' if ok and ne >= 4 else 'fail'}")
    # the opposite leaf: which 15m/1h/W states inside the rule to avoid
    worst = pd.Series(dt.tree_.value[:, 0, 0], index=range(dt.tree_.node_count))[np.unique(dt.apply(X.loc[m, ADD]))].idxmin()
    print(f"     worst leaf inside the rule, test: {st(R_[TE & R_.RULE & (lf == worst)], x)}")

# ---------------- (e) rolling ----------------
print("\n(e) ROLLING: cascade tree refit each year on the prior 24 months of flips, scoring that year (top fifth by that window's cut)")
for x in ('X1', 'X2'):
    top = pd.Series(False, index=R_.index)
    for Y in range(2020, 2027):
        w = (R_.t >= f'{Y - 2}-01-01') & (R_.t < f'{Y}-01-01'); s = R_.yr == Y
        tr_ = fit_cascade(X[w], R_.loc[w, f'XRF_{x}'], ['W', 'D', '4h', '1h', '15m'])
        top[s] = pred_cascade(tr_, X[s]) >= np.quantile(pred_cascade(tr_, X[w]), .8)
    print(f"\n  == exit {x}")
    for Y in range(2020, 2027):
        g = R_[R_.yr == Y]
        print(f"    {Y}: rolling top {st(g[top[g.index]], x)}\n          ALIGN       {st(g[g.ALIGN], x)}\n          964c rule   {st(g[g.RULE], x)}")
    g = R_[R_.yr >= 2022]; print(f"    2022+ pooled: rolling top {st(g[top[g.index]], x)} | ALIGN {st(g[g.ALIGN], x)} | rule {st(g[g.RULE], x)}")
    R_[f'roll_{x}'] = top
R_[['tk', 't', 'half', 'era', 'nbull', 'RULE', 'ALIGN', 'casc_X1', 'casc_X2', 'roll_X1', 'roll_X2']].to_pickle('/home/claude/data938/s965.pkl')
