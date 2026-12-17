"""757d: grade the live large-cap screener's conditions (descriptive overlay)."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive, yclose
from report_757_macro_intensity import prior
from report_755_regime_switch import daily_reads
from vector_pine import run_state_machine
RAW = pd.read_pickle(SP + 'daily660.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R']
q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float).reindex(R.index)
vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True)
R['DISP'] = daily_reads(RAW, sorted(S.tk.unique()))['DISP'].reindex(R.index)
R['GROWTHOK'] = 1 - R.GROWTH; R['NOINFL'] = 1 - R.INFLRISK
FAV = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL']; R['GRADE'] = R[FAV].sum(axis=1, min_count=4)
S = pd.concat([S, prior(R[FAV + ['GRADE', 'DISP', 'RATEVOL', 'DISCOUNT']], S.entry.values)], axis=1)
order = S.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(S), bool)
for j in order:
    e = S.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(S.exit.values[j]); took[j] = True
S['TOOK'] = took; yr = S.entry.dt.year
ERAS = [('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
def row(m, col='ret'):
    x = S[m][col]; return f"{x.mean():+.2%} win {(x > 0).mean():.0%} (n {len(x)})"
print(f"757d: {len(S)} live candidates, {int(took.sum())} taken trades; grade share: " + ' '.join(f"{k}/4 {(S.GRADE == k).mean():.0%}" for k in range(5)))
for nm, base in (('CANDIDATES', np.ones(len(S), bool)), ('TAKEN TRADES', S.TOOK.values)):
    print(f"\n  {nm} by GRADE (all | " + ' | '.join(e for e, _, _ in ERAS) + ')')
    for k in range(5):
        m = base & (S.GRADE == k).values
        print(f"   {k}/4: {row(m)} | " + ' | '.join(row(m & ((yr >= a) & (yr <= b)).values) for _, a, b in ERAS))
print('\n  TAKEN TRADES by single condition, on | off (all eras; then 19-21 / 22-23 / 24-26 on-minus-off)')
for c in FAV + ['DISP', 'RATEVOL', 'DISCOUNT']:
    on, off = S.TOOK & (S[c] == 1), S.TOOK & (S[c] == 0)
    d = [S[on & (yr >= a) & (yr <= b)].ret.mean() - S[off & (yr >= a) & (yr <= b)].ret.mean() for _, a, b in ERAS]
    print(f"   {c:8s} on {row(on)} | off {row(off)} | diff by era " + ' / '.join(f"{x:+.2%}" for x in d))
