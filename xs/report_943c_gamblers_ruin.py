"""943c (declared in IDEOLOGY before results): the gambler's-ruin null. EDGE = HIT2 - stop / (2 ATR + stop).
Reads /home/claude/data938/events943b.pkl (943 build + 943b columns). Run from the repo root."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
E = pd.read_pickle('/home/claude/data938/events943b.pkl'); TFS = ['15m', '1h', '4h', 'D']
E['EDGE'] = E.HIT2 - E.FPP0; E['R'] = (E.ret / (E.stop_atr * E.atrp)).clip(-10, 10)
E['TODm'] = (E.t.dt.hour * 60 + E.t.dt.minute).where(E.tf.isin(['15m', '1h']), np.nan)
OLD = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS']; NEW = ['VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT']
OUTS = ['BRE', 'BRE_OPP', 'RVOL']; ALL = OLD + NEW + OUTS + ['stop_atr', 'side', 'TODm']
def t_(x): x = x.dropna(); return x.mean() / (x.std() / np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan

print(f'943c GAMBLER\'S-RUIN NULL on {len(E):,} flips. EDGE = HIT2 - stop/(2 ATR + stop): the share reaching +2 ATR before the vector exit, minus what a driftless random walk would give with that stop.')
print('R = return at the vector exit / stop distance (clipped +-10). Under the null both EDGE and mean R are 0 at any stop distance.\n')
print('(a) MEAN EDGE and mean R by timeframe and side (t-stat), and by era')
for tf in TFS:
    G = E[E.tf == tf]; s = []
    for sd, g in G.groupby('side'):
        s.append(f"{'long' if sd == 1 else 'short'}: EDGE {g.EDGE.mean():+.3f} (t {t_(g.EDGE):+.1f}), R {g.R.mean():+.3f} (t {t_(g.R):+.1f}), HIT2 {g.HIT2.mean():.0%} vs null {g.FPP0.mean():.0%}")
    eras = ' ; '.join(f"{e} {g.EDGE.mean():+.3f}/{g.R.mean():+.2f}R" for e, g in G.groupby('era'))
    print(f"  {tf:3s} " + ' | '.join(s) + f"\n       eras EDGE/R: {eras}")

print('\n(b) STOP-DISTANCE FIFTHS: is the fallout of tight flips geometry (EDGE and R flat) or chop (EDGE and R lower when tight)?  cells: stop ATR / win / hit2 / null / EDGE / mean R / fallout')
for tf in TFS:
    G = E[E.tf == tf]; qs = G[G.half == 'train'].stop_atr.quantile([.2, .4, .6, .8]).values; g = G.assign(q=np.digitize(G.stop_atr, qs))
    t = g.groupby('q').agg(s=('stop_atr', 'median'), w=('WIN', 'mean'), h=('HIT2', 'mean'), n0=('FPP0', 'mean'), e=('EDGE', 'mean'), r=('R', 'mean'), fo=('FALLOUT', 'mean'))
    halves = []
    for hf in ('train', 'test'):
        q = g[g.half == hf].groupby('q').agg(e=('EDGE', 'mean'), r=('R', 'mean')); halves.append(f"{hf} EDGE " + ' '.join(f"{v:+.3f}" for v in q.e) + " R " + ' '.join(f"{v:+.2f}" for v in q.r))
    print(f"  {tf:3s} " + ' | '.join(f"{r.s:.2f}/{r.w:.0%}/{r.h:.0%}/{r.n0:.0%}/{r.e:+.3f}/{r.r:+.2f}/{r.fo:.0%}" for _, r in t.iterrows()) + '\n       ' + ' || '.join(halves))

print('\n(c) EDGE BY READ (fifths, cuts from 2019-21; time of day in buckets). cells: EDGE / mean R, lowest -> highest. "same way" = top-minus-bottom EDGE has one sign in both halves')
TODB = [630, 720, 840]
for tf in TFS:
    G = E[E.tf == tf]; tr = G[G.half == 'train']; print(f'  -- {tf}')
    for rd in OLD + NEW + OUTS + (['TODm'] if tf in ('15m', '1h') else []):
        qs = TODB if rd == 'TODm' else tr[rd].dropna().quantile([.2, .4, .6, .8]).values
        if len(np.unique(qs)) < len(qs): continue
        g = G[G[rd].notna()].assign(q=lambda d: np.digitize(d[rd], qs)); t = g.groupby('q').agg(e=('EDGE', 'mean'), r=('R', 'mean'))
        sg = [np.sign(x.iloc[-1] - x.iloc[0]) for x in (g[g.half == h].groupby('q').EDGE.mean() for h in ('train', 'test'))]
        lab = 'TOD 9:30/10:30/12/14' if rd == 'TODm' else rd
        print(f"     {lab:20s} " + ' | '.join(f"{t.e.iat[i]:+.3f}/{t.r.iat[i]:+.2f}" for i in range(len(t))) + f"   {'same way' if sg[0] == sg[1] != 0 else 'FLIPS'}")

print('\n(d) EDGE MODEL (boosting regressor, depth 3, fit 2019-21 on every read + stop distance + side + time of day). Top fifth = above the 2019-21 80th percentile of predicted EDGE.')
ok_tf = []
for tf in TFS:
    G = E[E.tf == tf].copy(); tr = G[G.half == 'train']; FS = ALL if tf in ('15m', '1h') else [f for f in ALL if f != 'TODm']
    m = HGBR(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0).fit(tr[FS], tr.EDGE)
    G['pe'] = m.predict(G[FS]); cut = np.quantile(G.loc[G.half == 'train', 'pe'], .8); G['top'] = G.pe >= cut; ok = True; txt = []
    for hf in ('train', 'test'):
        g = G[G.half == hf]; tp = g[g.top]; ok &= (tp.EDGE.mean() > 0) and (tp.EDGE.mean() > g.EDGE.mean()) and (tp.R.mean() > g.R.mean())
        txt.append(f"{hf}: top EDGE {tp.EDGE.mean():+.3f} R {tp.R.mean():+.2f} win {tp.WIN.mean():.0%} hit2 {tp.HIT2.mean():.0%} ret {tp.ret.mean():+.2%} (n {len(tp)}) vs all {g.EDGE.mean():+.3f} / {g.R.mean():+.2f} / {g.WIN.mean():.0%} / {g.HIT2.mean():.0%} / {g.ret.mean():+.2%}")
    ne = 0; es = []
    for e, g in G.groupby('era'):
        tp = g[g.top]
        if len(tp) < 20: continue
        good = (tp.EDGE.mean() > 0) and (tp.EDGE.mean() > g.EDGE.mean()) and (tp.R.mean() > g.R.mean()); ne += good; es.append(f"{e} {tp.EDGE.mean():+.3f}/{tp.R.mean():+.2f}R vs {g.EDGE.mean():+.3f}/{g.R.mean():+.2f}R")
    passed = ok and ne >= 4; ok_tf += [tf] if passed else []
    corr = np.corrcoef(G.loc[G.half == 'test', 'pe'], G.loc[G.half == 'test', 'EDGE'])[0, 1]
    print(f"  {tf:3s} " + ' | '.join(txt) + f"\n       test corr(pred, EDGE) {corr:+.3f} | eras {ne}/5: " + ' ; '.join(es) + f" -> {'OK' if passed else 'no'}")
print(f"  PASS(d): {len(ok_tf)}/4 ({', '.join(ok_tf) or 'none'}) -> {'PASS' if len(ok_tf) >= 3 else 'FAIL'}")
E.to_pickle('/home/claude/data938/events943c.pkl')
