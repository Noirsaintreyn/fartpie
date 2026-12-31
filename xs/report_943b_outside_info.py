"""943b (declared in IDEOLOGY before results): why 943 added nothing (redundancy) and information from outside the name's own price: breadth, participation, time of day.
Reads /home/claude/data938/events943.pkl built by report_943_remodel.py build. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import spearmanr
E = pd.read_pickle('/home/claude/data938/events943.pkl'); E['half'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
E['era'] = pd.cut(E.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
OLD = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS']; TFS = ['15m', '1h', '4h', 'D']
hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
STEP = {'15m': '15min', '1h': '60min', '4h': None, 'D': None}

# breadth: other names flipping the same / other side on the same timeframe at this bar or the bar before
def breadth(G, tf):
    G = G.sort_values('t'); ts = np.sort(G.t.unique()); idx = {t: k for k, t in enumerate(ts)}; G = G.assign(k=G.t.map(idx))
    cnt = G.groupby(['k', 'side']).size().unstack(fill_value=0).reindex(range(len(ts)), fill_value=0)
    for s in (1, -1):
        if s not in cnt: cnt[s] = 0
    same = []; opp = []
    for k, s in zip(G.k.values, G.side.values):
        a = cnt.at[k, s] - 1 + (cnt.at[k - 1, s] if k > 0 else 0); b = cnt.at[k, -s] + (cnt.at[k - 1, -s] if k > 0 else 0); same.append(a); opp.append(b)
    return pd.Series(same, index=G.index), pd.Series(opp, index=G.index)

# note: "bar before" = the previous timestamp at which ANY name flipped on this timeframe (close to the previous bar for 15m / 1h with 54 names)
for tf in TFS:
    m = E.tf == tf; a, b = breadth(E[m], tf); E.loc[a.index, 'BRE'] = a; E.loc[b.index, 'BRE_OPP'] = b
E['NETBRE'] = E.BRE - E.BRE_OPP
E['FPP0'] = E.stop_atr / (2 + E.stop_atr)
mins = E.t.dt.hour * 60 + E.t.dt.minute; E['TOD'] = pd.cut(mins, [0, 630, 720, 840, 1000], right=False, labels=['9:30-10:30', '10:30-12', '12-14', '14-16'])

print(f'943b on {len(E):,} flips (54 names, regular hours, 2018 to ~2026-09)')
print('\n(1) REDUNDANCY: Spearman and test AUC for HIT2')
dr = 0
for tf in TFS:
    g = E[E.tf == tf]; te = g[g.half == 'test']
    r1 = spearmanr(g.FPP, g.stop_atr, nan_policy='omit').correlation; r2 = spearmanr(g.JZ, g.FLIPBAR, nan_policy='omit').correlation
    a1 = AUC(te.HIT2[te.FPP.notna()], te.FPP.dropna()); a0 = AUC(te.HIT2, te.FPP0); a2 = AUC(te.HIT2, te.FLIPBAR); a3 = AUC(te.HIT2[te.JZ.notna()], te.JZ.dropna())
    dr += (a1 - a0) >= .005
    print(f"  {tf:3s}: rho(FPP, stop distance) {r1:+.2f}, rho(JZ, FLIPBAR) {r2:+.2f} | AUC FPP {a1:.3f} vs zero-drift FPP0 {a0:.3f} ({a1 - a0:+.3f}) | AUC JZ {a3:.3f} vs FLIPBAR {a2:.3f}")
print(f"  drift adds on {dr}/4 -> {'YES' if dr >= 3 else 'NO'}")

def fifths(G, rd, bins=None):
    tr = G[G.half == 'train']
    if bins is None:
        qs = tr[rd].dropna().quantile([.2, .4, .6, .8]).values
        if len(np.unique(qs)) < 4: return None
    else: qs = bins
    g = G[G[rd].notna()].assign(q=lambda d: np.digitize(d[rd], qs)); out = {}
    for hf in ('train', 'test', 'all'):
        gg = g if hf == 'all' else g[g.half == hf]; out[hf] = gg.groupby('q').agg(n=('WIN', 'size'), w=('WIN', 'mean'), h2=('HIT2', 'mean'), fo=('FALLOUT', 'mean'), r=('ret', 'mean'))
    return qs, out

print('\n(2) BREADTH and PARTICIPATION buckets. Cells: n / win / hit2 / fallout / ret. Rises = top bucket beats bottom on WIN and HIT2 in both halves.')
BINS = {'BRE': [1, 2, 4, 8], 'BRE_OPP': [1, 2, 4, 8], 'NETBRE': [-3, 0, 1, 4], 'RVOL': None}
rises = {}
for tf in TFS:
    G = E[E.tf == tf]; print(f'  -- {tf}')
    for rd in ('BRE', 'BRE_OPP', 'NETBRE', 'RVOL'):
        f = fifths(G, rd, BINS[rd])
        if f is None: continue
        qs, o = f; up = all((o[h].w.iloc[-1] > o[h].w.iloc[0]) and (o[h].h2.iloc[-1] > o[h].h2.iloc[0]) for h in ('train', 'test')); rises[(rd, tf)] = up
        t = o['all']; print(f"     {rd:7s} cuts {np.round(qs, 2).tolist()}: " + ' | '.join(f"{int(t.n.iat[i])}/{t.w.iat[i]:.0%}/{t.h2.iat[i]:.0%}/{t.fo.iat[i]:.0%}/{t.r.iat[i]:+.2%}" for i in range(len(t))) + f"   {'RISES both halves' if up else 'no'}")

print('\n(3) OLD vs OLD + outside info (same boosting as 943, fit 2019-21, test 2018 + 2022+, top fifth = above the 2019-21 80th percentile)')
for add in (['BRE', 'BRE_OPP'], ['RVOL'], ['BRE', 'BRE_OPP', 'RVOL']):
    for y in ('WIN', 'HIT2'):
        ok = []
        for tf in TFS:
            G = E[E.tf == tf].copy(); tr = G[G.half == 'train']; aucs = {}
            for nm, fs in (('old', OLD + ['side']), ('new', OLD + add + ['side'])):
                mdl = HGB(**hp).fit(tr[fs], tr[y]); G['p_' + nm] = mdl.predict_proba(G[fs])[:, 1]; cut = np.quantile(G.loc[G.half == 'train', 'p_' + nm], .8); G['top_' + nm] = G['p_' + nm] >= cut
                aucs[nm] = AUC(G.loc[G.half == 'test', y], G.loc[G.half == 'test', 'p_' + nm])
            better = all((G[(G.half == h) & G.top_new].WIN.mean() > G[(G.half == h) & G.top_old].WIN.mean()) and (G[(G.half == h) & G.top_new].ret.mean() > G[(G.half == h) & G.top_old].ret.mean()) for h in ('train', 'test'))
            te = G[G.half == 'test']; gain = aucs['new'] - aucs['old']
            if gain >= .01 and better: ok.append(tf)
            print(f"  +{'+'.join(add):16s} {y:4s} {tf:3s}: AUC {aucs['old']:.3f} -> {aucs['new']:.3f} ({gain:+.3f}) | test top new win {te[te.top_new].WIN.mean():.1%} hit2 {te[te.top_new].HIT2.mean():.1%} ret {te[te.top_new].ret.mean():+.2%} vs old {te[te.top_old].WIN.mean():.1%} / {te[te.top_old].HIT2.mean():.1%} / {te[te.top_old].ret.mean():+.2%} | better both halves {better}")
        print(f"  => +{'+'.join(add)} {y}: {len(ok)}/4 ({', '.join(ok) or 'none'}) -> {'PASS' if len(ok) >= 3 else 'FAIL'}")

print('\n(4) TIME OF DAY (15m, 1h): win / hit2 / fallout / ret by bucket, per half and era')
for tf in ('15m', '1h'):
    G = E[E.tf == tf]; t = G.groupby('TOD').agg(n=('WIN', 'size'), w=('WIN', 'mean'), h2=('HIT2', 'mean'), fo=('FALLOUT', 'mean'), r=('ret', 'mean'))
    print(f"  {tf}: " + ' | '.join(f"{i} n {int(r.n)} {r.w:.0%}/{r.h2:.0%}/{r.fo:.0%}/{r.r:+.2%}" for i, r in t.iterrows()))
    ok = True
    for h in ('train', 'test'):
        g = G[G.half == h].groupby('TOD').agg(w=('WIN', 'mean'), fo=('FALLOUT', 'mean')); ok &= (g.w['12-14'] < g.w['9:30-10:30']) and (g.fo['12-14'] > g.fo['9:30-10:30'])
        print(f"     {h}: " + ' | '.join(f"{i} {r.w:.0%}/{r.fo:.0%}" for i, r in g.iterrows()))
    ne = 0
    for e_, g in G.groupby('era'):
        q = g.groupby('TOD').agg(w=('WIN', 'mean'), fo=('FALLOUT', 'mean')); ne += (q.w['12-14'] < q.w['9:30-10:30']) and (q.fo['12-14'] > q.fo['9:30-10:30'])
    print(f"     midday worse than the open hour: both halves {ok}, eras {ne}/5 -> {'COUNTS' if ok and ne >= 4 else 'no'}")
E.to_pickle('/home/claude/data938/events943b.pkl')
