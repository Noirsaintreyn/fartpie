"""775: does the 10-year (IEF) vector state add to the large-cap grade (declared in IDEOLOGY.md before results)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive, yclose
from vector_pine import run_state_machine
RAW = pd.read_pickle(SP + 'daily660.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R']
B = pd.read_pickle('/home/claude/data772/r774_IEF.pkl')['S']
def prior_fresh(D, ts, maxd=10):
    out = []
    for c in D.columns:
        s = D[c].dropna(); idx = s.index.values; e = pd.DatetimeIndex(ts).normalize().values
        k = np.searchsorted(idx, e, side='left') - 1; v = np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
        age = (e - idx[np.clip(k, 0, None)]) / np.timedelta64(1, 'D'); out.append(pd.Series(np.where((k >= 0) & (age <= maxd), v, np.nan), name=c))
    return pd.concat(out, axis=1)
q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float).reindex(R.index)
vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
R['GROWTHOK'] = 1 - R.GROWTH; R['NOINFL'] = 1 - R.INFLRISK
FAV = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL']; R['GRADE'] = R[FAV].sum(axis=1, min_count=4)
BS = pd.DataFrame({'BW': (B.W == 1).astype(float).where(B.W.notna()), 'BD': (B.D == 1).astype(float).where(B.D.notna()),
                   'BWD': (~((B.W == -1) & (B.D == -1))).astype(float).where(B.W.notna() & B.D.notna()),
                   'B4': (B['4h'] == 1).astype(float).where(B['4h'].notna()), 'B1': (B['1h'] == 1).astype(float).where(B['1h'].notna())})
T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
S = pd.concat([S, prior_fresh(R[FAV + ['GRADE']], S.entry.values), prior_fresh(BS, S.entry.values, 7)], axis=1)
order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
for j in order:
    e = S.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(S.exit.values[j]); took[j] = True
S = S[took].reset_index(drop=True); yr = S.entry.dt.year
ERAS = [('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
def row(x): return f"{x.ret.mean():+.2%} win {(x.ret > 0).mean():.0%} (n {len(x)})" if len(x) else 'n 0'
print(f"775: {len(S)} taken trades {S.entry.min():%Y-%m-%d} -> {S.entry.max():%Y-%m-%d}; share with the 10-year favourable: " + ' '.join(f"{c} {S[c].mean():.0%}" for c in BS.columns))
res = {}
for c in BS.columns:
    on, off = S[c] == 1, S[c] == 0; d = []; ns = []
    for _, a, b in ERAS:
        e = (yr >= a) & (yr <= b); d.append(S[on & e].ret.mean() - S[off & e].ret.mean()); ns.append((int((on & e).sum()), int((off & e).sum())))
    ok_eras = [x for x, n in zip(d, ns) if min(n) >= 100]
    ok = len(ok_eras) >= 2 and (all(x >= .0015 for x in ok_eras) or all(x <= -.0015 for x in ok_eras))
    res[c] = (ok, d)
    print(f"  {c:3s} on {row(S[on])} | off {row(S[off])} | " + ' / '.join(f"{x:+.2%} ({a}/{b})" for x, (a, b) in zip(d, ns)) + ('  -> PASS step 1' if ok and c in ('BW', 'BD', 'BWD') else ''))
def split(g, lo):
    out = []
    for e in [np.ones(len(S), bool)] + [((yr >= a) & (yr <= b)).values for _, a, b in ERAS]:
        m = e & g.notna().values; hi_, lo_ = S[m & (g > lo).values].ret.mean(), S[m & (g <= lo).values].ret.mean(); out.append(hi_ - lo_)
    return out
base = split(S.GRADE, 1); print(f"\n  4-pt grade 2-4 minus 0-1: all {base[0]:+.2%} | " + ' / '.join(f"{n} {x:+.2%}" for (n, _, _), x in zip(ERAS, base[1:])))
for c in ('BW', 'BD', 'BWD'):
    G5 = S.GRADE + S[c]; sp = split(G5, 2); better = sum(x > y for x, y in zip(sp[1:], base[1:]))
    print(f"  5-pt (+{c}) 3-5 minus 0-2: all {sp[0]:+.2%} | " + ' / '.join(f"{n} {x:+.2%}" for (n, _, _), x in zip(ERAS, sp[1:])) + f"  -> larger overall {'YES' if sp[0] > base[0] else 'no'}, eras {better}/3" + ('  JOINS' if res[c][0] and sp[0] > base[0] and better >= 2 else ''))
    print('     by 5-pt grade: ' + ' | '.join(f"{k}: {row(S[G5 == k])}" for k in range(6)))
print('\n  4-pt grade by level: ' + ' | '.join(f"{k}: {row(S[S.GRADE == k])}" for k in range(5)))
print('\n  GRADE 2 vs 3 split by the 10-year (Rey: why is 2/4 better than 3/4)')
for g in (2, 3):
    for c in ('BW', 'BD'):
        print(f"   grade {g}, {c} favourable: {row(S[(S.GRADE == g) & (S[c] == 1)])} | unfavourable: {row(S[(S.GRADE == g) & (S[c] == 0)])}")
    print(f"   grade {g} share with 10-year under weekly: {(S[S.GRADE == g].BW == 0).mean():.0%}, under daily: {(S[S.GRADE == g].BD == 0).mean():.0%}")
print('\n  4h / 1h (2024-26 only, not judged): ' + ' | '.join(f"{c} on {row(S[(S[c] == 1) & (yr >= 2024)])} off {row(S[(S[c] == 0) & (yr >= 2024)])}" for c in ('B4', 'B1')))
L = R[FAV + ['GRADE']].dropna().iloc[-1]; print(f"\n  NOW: 4-pt grade {int(L.GRADE)}/4 (as of {R[FAV + ['GRADE']].dropna().index[-1].date()}); 10-year weekly {'above' if B.W.iloc[-1] == 1 else 'UNDER'}, daily {'above' if B.D.iloc[-1] == 1 else 'UNDER'} ({B.index[-1].date()})")
