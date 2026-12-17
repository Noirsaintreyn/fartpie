"""776: weighted -2..+2 conditions score for the large-cap book (declared in IDEOLOGY.md before results)."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive, yclose
from report_755_regime_switch import daily_reads
from vector_pine import run_state_machine
RAW = pd.read_pickle(SP + 'daily660.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R'].copy(); R9 = pd.read_pickle(SP + 'r759.pkl')
B = pd.read_pickle('/home/claude/data772/r774_IEF.pkl')['S']; HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float).reindex(R.index)
vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
R['GROWTHOK'] = 1 - R.GROWTH; R['NOINFL'] = 1 - R.INFLRISK; R['NORATEVOL'] = 1 - R.RATEVOL; R['NODISCOUNT'] = 1 - R.DISCOUNT
T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
R['DISPLOW'] = daily_reads(RAW, sorted(S.tk.unique()))['DISP'].reindex(R.index)
for c, k in (('HYIEF', 'HYIEF'), ('BRKHI', 'BRK_LC'), ('VIXTS', 'VIXTS'), ('CRTIGHT', 'CR_TREND')): R[c] = R9[k].reindex(R.index)
R['NOEVENT'] = (1 - R9.EVENT).reindex(R.index)
z = clean(RAW['QQQ']); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]
gk = (0.5 * np.log(z.high / z.low) ** 2 - (2 * np.log(2) - 1) * np.log(z.close / z.open) ** 2).clip(lower=1e-8)
hf = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
R['HARREL'] = (hf < np.sqrt(gk.rolling(22).mean())).astype(float).where(hf.notna()).reindex(R.index)
R['BONDW'] = (B.W == 1).astype(float).where(B.W.notna()).reindex(R.index)
READS = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL', 'NORATEVOL', 'NODISCOUNT', 'DISPLOW', 'HYIEF', 'BRKHI', 'VIXTS', 'CRTIGHT', 'NOEVENT', 'HARREL', 'BONDW']
def prior_fresh(D, ts, maxd=10):
    out = []
    for c in D.columns:
        s = D[c].dropna(); idx = s.index.values; e = pd.DatetimeIndex(ts).normalize().values
        k = np.searchsorted(idx, e, side='left') - 1; v = np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
        age = (e - idx[np.clip(k, 0, None)]) / np.timedelta64(1, 'D'); out.append(pd.Series(np.where((k >= 0) & (age <= maxd), v, np.nan), name=c))
    return pd.concat(out, axis=1)
S = pd.concat([S, prior_fresh(R[READS], S.entry.values)], axis=1)
S['NOEVENT'] = S.entry.dt.normalize().map(R['NOEVENT']).values                       # event: the entry day itself (as 759)
order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
for j in order:
    e = S.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(S.exit.values[j]); took[j] = True
S = S[took].reset_index(drop=True); yr = S.entry.dt.year.values
S['GRADE'] = S[['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL']].sum(axis=1, min_count=4)
ERAS = [('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
def diffs(c, eras):
    d, ns = [], []
    for _, a, b in eras:
        e = (yr >= a) & (yr <= b); on, off = S[e & (S[c] == 1).values].ret, S[e & (S[c] == 0).values].ret
        d.append(on.mean() - off.mean() if min(len(on), len(off)) >= 100 else np.nan); ns.append((len(on), len(off)))
    return d, ns
def weights(eras, verbose):
    W = {}
    for c in READS:
        d, ns = diffs(c, eras); rec = d[-1]; oth = [x for x in d[:-1] if x == x]
        e = np.isin(yr, list(range(eras[0][1], eras[-1][2] + 1))); alld = S[e & (S[c] == 1).values].ret.mean() - S[e & (S[c] == 0).values].ret.mean()
        if rec == rec and rec >= .003 and any(x > 0 for x in oth): w = 2
        elif rec == rec and rec >= .001 and alld > 0: w = 1
        elif rec != rec and oth and all(x >= .0015 for x in oth): w = 1
        else: w = 0
        W[c] = w
        if verbose: print(f"  {c:10s} w {w} | on-off " + ' / '.join(f"{n} {x:+.2%}" if x == x else f"{n} n/a" for (n, _, _), x in zip(eras, d)) + f" | all {alld:+.2%} | n on/off " + ' '.join(f"{a}/{b}" for a, b in ns) + f" | fav share {S[c].mean():.0%}")
    return W
def score(W): return sum(W[c] * (2 * S[c] - 1) for c in READS if W[c] > 0)
def bands(sc):
    return pd.cut(sc, [-99, -3, -1, 0, 2, 99], labels=['<=-3', '-2..-1', '0', '+1..+2', '>=+3'])
def table(sc, eras, label):
    bd = bands(sc); print(f"\n  {label}: by band (mean / win / n)")
    for b in bd.cat.categories:
        m = (bd == b).values; x = S[m].ret
        print(f"   {b:7s} all {x.mean():+.2%} win {(x > 0).mean():.0%} n {len(x):4d} | " + ' | '.join(f"{n} {S[m & (yr >= a) & (yr <= c)].ret.mean():+.2%} ({int((m & (yr >= a) & (yr <= c)).sum())})" for n, a, c in eras))
def split(g, cut, eras):
    out = []
    for e in [np.ones(len(S), bool)] + [(yr >= a) & (yr <= b) for _, a, b in eras]:
        m = e & g.notna().values; out.append(S[m & (g > cut).values].ret.mean() - S[m & (g <= cut).values].ret.mean())
    return out
print(f"776: {len(S)} taken trades {S.entry.min():%Y-%m-%d} -> {S.entry.max():%Y-%m-%d}\n\nWEIGHTS (all eras, 24-26 = recent)")
W = weights(ERAS, True); sc = score(W); S['SCORE'] = sc
print(f"\n  weights: {W}\n  max score +{sum(W.values())}; score distribution: " + ' '.join(f"{k}:{v}" for k, v in sc.value_counts().sort_index().items()))
table(sc, ERAS, 'SCORE (in-sample weights)')
g4 = split(S.GRADE, 1, ERAS); s4 = split(sc, 0, ERAS)
print(f"\n  4-pt grade 2-4 minus 0-1: all {g4[0]:+.2%} | " + ' / '.join(f"{n} {x:+.2%}" for (n, _, _), x in zip(ERAS, g4[1:])))
print(f"  SCORE > 0 minus <= 0:     all {s4[0]:+.2%} | " + ' / '.join(f"{n} {x:+.2%}" for (n, _, _), x in zip(ERAS, s4[1:])))
st = split(sc, 2, ERAS); print(f"  SCORE >= 3 minus <= 2:    all {st[0]:+.2%} | " + ' / '.join(f"{n} {x:+.2%}" for (n, _, _), x in zip(ERAS, st[1:])))
print('\nHONEST CHECK: weights from 2019-23 only (22-23 = recent), applied to 2024-26')
W2 = weights(ERAS[:2], True); sc2 = score(W2); print(f"  weights 19-23: {W2}")
m = yr >= 2024; x = pd.Series(sc2)[m]
for b in bands(x).cat.categories:
    k = (bands(x) == b).values; r = S[m].ret.values[k]; print(f"   24-26 {b:7s} {r.mean():+.2%} win {(r > 0).mean():.0%} n {len(r)}")
hi, lo = S[m & (sc2 > 0).values].ret.mean(), S[m & (sc2 <= 0).values].ret.mean(); print(f"   24-26 score>0 minus <=0: {hi - lo:+.2%} (4-pt grade 2-4 minus 0-1 in 24-26: {g4[3]:+.2%})")
json.dump(dict(weights=W, weights_1923=W2, bands={b: [round(float(S[(bands(sc) == b).values].ret.mean()) * 100, 2), round(float((S[(bands(sc) == b).values].ret > 0).mean()) * 100), int((bands(sc) == b).sum())] for b in bands(sc).cat.categories},
               levels={int(k): [round(float(S[sc == k].ret.mean()) * 100, 2), round(float((S[sc == k].ret > 0).mean()) * 100), int((sc == k).sum())] for k in sorted(sc.dropna().unique())},
               bands_2426={b: [round(float(S[(bands(sc) == b).values & m].ret.mean()) * 100, 2), int(((bands(sc) == b).values & m).sum())] for b in bands(sc).cat.categories}),
          open('/home/claude/data772/s776.json', 'w'), indent=1)
S.to_pickle('/home/claude/data772/s776.pkl')
