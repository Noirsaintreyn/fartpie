"""757b: descriptive macro overlay readout on the 757 measures."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import naive
from report_757_macro_intensity import prior, MEAS
M4 = ['RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK']; TODAY = {'RATEVOL': 1, 'DISCOUNT': 0, 'GROWTH': 1, 'INFLRISK': 0}
X = pd.read_pickle(SP + 'r757.pkl'); R = X['R']; RAW = pd.read_pickle(SP + 'daily660.pkl')
spy = clean(RAW['SPY']).close; spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]
F = pd.DataFrame({h: spy.shift(-h) / spy - 1 for h in (21, 63, 126)}, index=spy.index)
Dd = R.join(F).loc['2009-01-01':].dropna(subset=['INT'])
T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True); S = pd.concat([S, prior(R[M4 + ['INT']], S.entry.values)], axis=1)
B0 = pd.read_pickle(SP + 'r755d.pkl')['B0'].reset_index(drop=True); B0 = pd.concat([B0.drop(columns=[c for c in MEAS if c in B0]), prior(R[M4 + ['INT']], B0.t.values)], axis=1)
def spyrow(m):
    z = Dd[m]; return ' | '.join(f"{h}d mean {z[h].mean():+.1%} med {z[h].median():+.1%} up {(z[h] > 0).mean():.0%}" for h in (21, 63, 126)) + f" (days {int(m.sum())})"
print('757b SPY forward returns by macro INTENSITY (2009+):')
for k in range(5): print(f"  {k}/4: " + spyrow(Dd.INT == k))
print(f"  all : " + spyrow(Dd.INT.notna()))
print('\n  per pick / candidate by INTENSITY: HIGHPROB (2018+) | LIVE (2019-08+)')
for k in range(5):
    h, l = B0[B0.INT == k].net, S[S.INT == k].ret
    print(f"  {k}/4: HP {h.mean():+.2%} win {(h > 0).mean():.0%} (n {len(h)}) | LIVE {l.mean():+.2%} win {(l > 0).mean():.0%} (n {len(l)})")
def same(df): return np.logical_and.reduce([df[m] == v for m, v in TODAY.items()])
m = same(Dd); yrs = Dd[m].index.year.value_counts().sort_index()
print(f"\n  TODAY'S STATE (rates vol high, growth slowing, cash-flow tape, no energy-inflation risk): {m.mean():.0%} of days since 2009; years: " + ' '.join(f"{y}:{n}" for y, n in yrs.items()))
print('   SPY: ' + spyrow(m))
h, l = B0[same(B0)].net, S[same(S)].ret
print(f"   HP picks {h.mean():+.2%} med {h.median():+.2%} win {(h > 0).mean():.0%} (n {len(h)}) vs all HP {B0.net.mean():+.2%} | LIVE {l.mean():+.2%} win {(l > 0).mean():.0%} (n {len(l)}) vs all LIVE {S.ret.mean():+.2%}")
yb = pd.DatetimeIndex(B0[same(B0)].t).year; print('   HP picks in this state by year: ' + ' '.join(f"{y}: {B0[same(B0)][yb == y].net.mean():+.1%} (n {int((yb == y).sum())})" for y in sorted(set(yb))))
