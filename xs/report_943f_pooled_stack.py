"""943f (declared in IDEOLOGY before results): pooled rolling XR model across timeframes, and a no-model agreement stack. Reads events943e.pkl. Run from the repo root."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
E = pd.read_pickle('/home/claude/data938/events943e.pkl').sort_values('t').reset_index(drop=True); TFS = ['15m', '1h', '4h', 'D']
E['tfn'] = E.tf.map({'15m': 0, '1h': 1, '4h': 2, 'D': 3}); E['TODm'] = np.where(E.tf == 'D', np.nan, E.TODm)
OLD = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS']; NEW = ['VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP']
FS = OLD + NEW + ['BRE', 'BRE_OPP', 'RVOL', 'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp', 'TODm', 'tfn']
hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0)
STEPDAYS = {'15m': 1 / 26, '1h': 1 / 7, '4h': 1 / 2, 'D': 1.0}
E['t_exit'] = E.t + pd.to_timedelta(np.ceil(E.bars * E.tf.map(STEPDAYS) * 7 / 5) + 1, unit='D')

def evaluate(G, label):
    ok = True; txt = []
    for hf in ('train', 'test'):
        g = G[(G.half == hf) & G.score.notna()]; tp = g[g.top]
        if len(tp) < 20: ok = False; txt.append(f"{hf}: too few"); continue
        ok &= (tp.R.mean() > g.R.mean()) and (tp.XR.mean() > g.XR.mean())
        txt.append(f"{hf}: top win {tp.WIN.mean():.1%} R {tp.R.mean():+.2f} XR {tp.XR.mean():+.2f} peak {tp.mfe.median():.2f} (n {len(tp)}) vs all {g.WIN.mean():.1%} / {g.R.mean():+.2f} / {g.XR.mean():+.2f} / {g.mfe.median():.2f}")
    ne = 0; es = []
    for e, g in G[G.score.notna()].groupby('era'):
        tp = g[g.top]
        if len(tp) < 15: continue
        good = (tp.R.mean() > g.R.mean()) and (tp.XR.mean() > g.XR.mean()); ne += good; es.append(f"{e} {tp.WIN.mean():.0%}/{tp.R.mean():+.2f}R vs {g.WIN.mean():.0%}/{g.R.mean():+.2f}R")
    p = ok and ne >= 4; print(f"  {label} " + ' | '.join(txt) + f"\n        eras {ne}: " + ' ; '.join(es) + f" -> {'OK' if p else 'no'}"); return p

print(f'943f on {len(E):,} real flips (54 names, regular hours).\n(1) POOLED XR MODEL (all timeframes in one model, timeframe as a feature). Top fifth = above the 80th percentile of the model\'s own training predictions for that timeframe.')
tr = E[E.half == 'train']; m = HGBR(**hp).fit(tr[FS], tr.XR); E['p1'] = m.predict(E[FS]); ptr = pd.Series(m.predict(tr[FS]), index=tr.index)
E['p2'] = np.nan; E['top2'] = False
for ms in pd.date_range('2018-01-01', E.t.max(), freq='MS'):
    known = E[(E.t_exit < ms) & (E.t >= ms - pd.DateOffset(months=24))]
    if len(known) < 5000: continue
    mm = HGBR(**hp).fit(known[FS], known.XR); kp = pd.Series(mm.predict(known[FS]), index=known.index)
    idx = E.index[(E.t >= ms) & (E.t < ms + pd.offsets.MonthBegin(1))]
    if not len(idx): continue
    sc = mm.predict(E.loc[idx, FS]); E.loc[idx, 'p2'] = sc
    for tf in TFS:
        ii = idx[E.loc[idx, 'tf'].values == tf]; kk = kp[known.tf == tf]
        if len(ii) and len(kk) > 50: E.loc[ii, 'top2'] = E.loc[ii, 'p2'] >= np.quantile(kk, .8)
res = {'M1': [], 'M2': []}
for tf in TFS:
    G = E[E.tf == tf].copy(); cut = np.quantile(ptr[tr.tf == tf], .8)
    G['score'] = G.p1; G['top'] = G.p1 >= cut
    if evaluate(G, f'M1 {tf:3s}'): res['M1'].append(tf)
    G['score'] = G.p2; G['top'] = G.top2
    if evaluate(G, f'M2 {tf:3s}'): res['M2'].append(tf)
for k, v in res.items(): print(f"  PASS {k}: {len(v)}/4 ({', '.join(v) or 'none'}) -> {'PASS' if len(v) >= 3 else 'FAIL'}")

print('\n(2) AGREEMENT STACK = HTF agrees + SPY agrees + 4 or more other names flipping the same way at this bar or the one before (0-3). cells: n / win / R / XR / peak')
E['STACK'] = (E.HTF_AGREE > 0).astype(int) + (E.MKT_AGREE > 0).astype(int) + (E.BRE >= 4).astype(int)
ok_tf = []
for tf in TFS:
    G = E[(E.tf == tf) & E.HTF_AGREE.notna() & E.MKT_AGREE.notna()]
    t = G.groupby('STACK').agg(n=('R', 'size'), w=('WIN', 'mean'), r=('R', 'mean'), xr=('XR', 'mean'), pk=('mfe', 'median'))
    hv = []; good = True
    for hf in ('train', 'test'):
        g = G[G.half == hf]; a, b = g[g.STACK == 3], g[g.STACK <= 1]; good &= (a.R.mean() > b.R.mean()) and (a.XR.mean() > b.XR.mean())
        hv.append(f"{hf}: stack 3 win {a.WIN.mean():.0%} R {a.R.mean():+.2f} XR {a.XR.mean():+.2f} (n {len(a)}) vs 0-1 {b.WIN.mean():.0%} / {b.R.mean():+.2f} / {b.XR.mean():+.2f} (n {len(b)})")
    ne = 0; es = []
    for e, g in G.groupby('era'):
        a, b = g[g.STACK == 3], g[g.STACK <= 1]
        if len(a) < 15: continue
        q = (a.R.mean() > b.R.mean()) and (a.XR.mean() > b.XR.mean()); ne += q; es.append(f"{e} {a.WIN.mean():.0%}/{a.R.mean():+.2f}R vs {b.WIN.mean():.0%}/{b.R.mean():+.2f}R")
    p = good and ne >= 4; ok_tf += [tf] if p else []
    print(f"  {tf:3s} " + ' | '.join(f"{i}: {int(r.n)}/{r.w:.0%}/{r.r:+.2f}/{r.xr:+.2f}/{r.pk:.2f}" for i, r in t.iterrows()) + '\n        ' + ' || '.join(hv) + f"\n        eras {ne}: " + ' ; '.join(es) + f" -> {'OK' if p else 'no'}")
    for sd in (1, -1):
        g = G[G.side == sd]; t2 = g.groupby('STACK').agg(n=('R', 'size'), w=('WIN', 'mean'), r=('R', 'mean'))
        print(f"        {'long ' if sd == 1 else 'short'} by stack: " + ' | '.join(f"{i}: {int(r.n)}/{r.w:.0%}/{r.r:+.2f}R" for i, r in t2.iterrows()))
print(f"  PASS(2): {len(ok_tf)}/4 ({', '.join(ok_tf) or 'none'}) -> {'PASS' if len(ok_tf) >= 3 else 'FAIL'}")
E.to_pickle('/home/claude/data938/events943f.pkl')
