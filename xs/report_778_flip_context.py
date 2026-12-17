"""778: flip context lookup for the signal note (declared in IDEOLOGY.md before results). -> live_data/context_stats.json"""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import naive, yclose
from vector_pine import run_state_machine
RAW = pd.read_pickle(SP + 'daily660.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R'].copy(); HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float).reindex(R.index)
vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
R['GRADE'] = R[['SPYBULL', 'VIXCALM']].sum(axis=1) + (1 - R.GROWTH) + (1 - R.INFLRISK)
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
def har_x(q):
    gk = (0.5 * np.log(q.high / q.low) ** 2 - (2 * np.log(2) - 1) * np.log(q.close / q.open) ** 2).clip(lower=1e-8)
    f = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    return f / np.sqrt(gk.rolling(22).mean())
HX = {}
for tk in C.tk.unique():
    if tk in RAW: z = clean(RAW[tk]); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]; HX[tk] = har_x(z)
def prior(s, ts):
    ix = s.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
C['HARX'] = np.nan
for tk, g in C.groupby('tk'):
    if tk in HX: C.loc[g.index, 'HARX'] = prior(HX[tk], g.entry.values)
C['GRADE'] = prior(R['GRADE'].dropna(), C.entry.values)
C['GB'] = np.select([C.GRADE <= 1, C.GRADE == 2, C.GRADE >= 3], ['0-1', '2', '3-4'], 'na')
tr = C[C.entry.dt.year <= 2021]; CUTS = {f: [float(tr[f].quantile(1 / 3)), float(tr[f].quantile(2 / 3))] for f in ('ATRP15', 'RVOL15', 'HARX')}
for f, (a, b) in CUTS.items(): C[f + '_T'] = np.select([C[f] <= a, C[f] >= b, C[f].notna()], ['low', 'high', 'mid'], 'na')
print(f"778: {len(C)} candidates; cuts (2019-21): " + ', '.join(f"{f} {a:.4g} / {b:.4g}" for f, (a, b) in CUTS.items()) + f"; HARX > 1 on {(C.HARX > 1).mean():.0%}")
yr = C.entry.dt.year
for f in ('ATRP15', 'RVOL15', 'HARX'):
    print(f"  {f}: " + ' | '.join(f"{t} {C[C[f + '_T'] == t].ret.mean():+.2%} w{(C[C[f + '_T'] == t].ret > 0).mean():.0%}" for t in ('low', 'mid', 'high'))
          + ' || high-low ' + ' / '.join(f"{en} {C[(C[f + '_T'] == 'high') & yr.between(a, b)].ret.mean() - C[(C[f + '_T'] == 'low') & yr.between(a, b)].ret.mean():+.2%}" for en, a, b in (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))))
def cell(x):
    if not len(x): return None
    r = x.ret; r24 = x[x.entry.dt.year >= 2024].ret
    return dict(n=int(len(r)), won=int((r > 0).sum()), mean=round(float(r.mean()) * 100, 2), best10=round(float(r[r >= r.quantile(.9)].mean()) * 100, 2) if len(r) >= 10 else None,
                n24=int(len(r24)), mean24=round(float(r24.mean()) * 100, 2) if len(r24) else None)
OUT = dict(cuts=CUTS, har_coef=HC, levels={}, factors={})
for keys in (('GB', 'ATRP15_T', 'RVOL15_T', 'HARX_T'), ('GB', 'ATRP15_T', 'RVOL15_T'), ('GB', 'ATRP15_T'), ('GB',)):
    for k, g in C[C.GB != 'na'].groupby(list(keys)):
        k = k if isinstance(k, tuple) else (k,); OUT['levels']['|'.join(k)] = cell(g)
for f in ('ATRP15', 'RVOL15', 'HARX'):
    OUT['factors'][f] = {t: cell(C[C[f + '_T'] == t]) for t in ('low', 'mid', 'high')}
full = [v for k, v in OUT['levels'].items() if k.count('|') == 3]
print(f"  full cells: {len(full)}, median n {np.median([v['n'] for v in full]):.0f}, with n >= 30: {sum(v['n'] >= 30 for v in full)}")
for k in ('2|high|high|high', '2|high|high|mid', '2|low|low|low', '3-4|high|high|high', '0-1|low|low|low'):
    print(f"   {k:20s} {OUT['levels'].get(k)}")
json.dump(OUT, open('/home/claude/wt_main/live_data/context_stats.json', 'w'), indent=0, default=float); print('-> live_data/context_stats.json')
# ---- persistence check: do cell means built on 2019-23 carry into 2024-26?
K = ['GB', 'ATRP15_T', 'RVOL15_T', 'HARX_T']; A = C[(C.GB != 'na') & (C.entry.dt.year <= 2023)]; B = C[(C.GB != 'na') & (C.entry.dt.year >= 2024)].copy()
m = A.groupby(K).ret.agg(['mean', 'size']); m = m[m['size'] >= 30]['mean']
B['cellmean'] = [m.get(tuple(x), np.nan) for x in B[K].values]; B = B.dropna(subset=['cellmean'])
t1, t2 = B.cellmean.quantile([1 / 3, 2 / 3])
print(f"\nPERSISTENCE (cells from 2019-23 -> 2024-26 flips, n {len(B)}): top third of past cell means {B[B.cellmean >= t2].ret.mean():+.2%} (win {(B[B.cellmean >= t2].ret > 0).mean():.0%}) vs bottom third {B[B.cellmean <= t1].ret.mean():+.2%} (win {(B[B.cellmean <= t1].ret > 0).mean():.0%}); Spearman cell-mean vs return {B.cellmean.corr(B.ret, method='spearman'):+.3f}")
W2 = B.groupby(K).ret.agg(['mean', 'size']); W2 = W2[W2['size'] >= 30].join(m.rename('past'), how='inner'); print(f"  cell-level correlation past vs 2024-26 mean (cells with n >= 30 both): {W2['mean'].corr(W2['past']):+.2f} over {len(W2)} cells")
