"""Report 590 (Dec 1 2026): follow-up to 589 (Rey: model it as waves). DECLARED BEFORE RESULTS.
Wave-theory structure test: a flip that comes after a HEALTHY CORRECTION of the previous bull wave (wave 3 setup) should be an impulse (bigger peak) vs a flip after a FAILED correction (new low below the previous wave's start) or a shallow one.
Previous bull wave = from the low of the bear regime before it (L0) to the high of that bull regime (H1). Correction = lowest low of the current bear regime (L2). RET = (H1 - L2)/(H1 - L0): .0 = no correction, 1 = full retrace, >1 = new low.
Buckets (declared): SHALLOW RET < .382 ; HEALTHY .382-.786 ; DEEP .786-1.0 ; FAIL > 1.0. Prediction: HEALTHY has the highest P(peak >= +50%) and median peak in ATR multiples, same order train and test, within ATRP quintile (average of the 5 quintile gaps HEALTHY minus others).
Only flips that have a previous bull wave on the same stock (first flips of a series are dropped). Train 2019-21 / test 2022+; 2018 absent.
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from vector_pine import run_state_machine
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; f = pd.read_pickle(S + 'flips517.pkl'); f['d'] = pd.to_datetime(f.d); D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl'); R = []
for tk, g in f.groupby('tk'):
    q = D.get(tk)
    if q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index)
    try: reg = run_state_machine(q.assign(datetime=q.index))[0]
    except Exception: continue
    h, l = q.high.values, q.low.values
    for _, r in g.iterrows():
        if r.d not in q.index: continue
        i = q.index.get_loc(r.d)
        if not (reg[i] == 1 and reg[i - 1] != 1): continue
        j = i - 1
        while j > 0 and reg[j] != 1: j -= 1                                            # j = last bar of the previous bull regime
        if j < 2: continue
        k = j
        while k > 0 and reg[k] == 1: k -= 1                                            # k = last bar before that bull regime (end of the earlier bear)
        if k < 2: continue
        s = k
        while s > 0 and reg[s] != 1: s -= 1                                            # start of the earlier bear regime
        L0 = l[s + 1:k + 1].min() if k > s else l[k]; H1 = h[k + 1:j + 1].max(); L2 = l[j + 1:i + 1].min()
        if H1 <= L0: continue
        R.append(dict(yr=r.yr, ATRP=r.ATRP, PEAK=r.PEAK, RET=(H1 - L2) / (H1 - L0), PA=r.PEAK / r.ATRP))
G = pd.DataFrame(R); G['q'] = pd.qcut(G.ATRP, 5, labels=False); G['b'] = pd.cut(G.RET, [-9, .382, .786, 1.0, 99], labels=['SHALLOW', 'HEALTHY', 'DEEP', 'FAIL'])
print(f'flips with a previous bull wave: {len(G)} of {len(f)}')
def st(x): return f'n{len(x):4d}  P(peak>=50%) {(x.PEAK >= .5).mean() * 100:4.1f}%  P(>=100%) {(x.PEAK >= 1).mean() * 100:4.1f}%  median PEAK {x.PEAK.median() * 100:5.1f}%  median PA {x.PA.median():4.1f}'
for nm, m in (('train 2019-21', G.yr <= 2021), ('test 2022+', G.yr >= 2022)):
    X = G[m]; print(f'\n{nm}')
    for b in ['SHALLOW', 'HEALTHY', 'DEEP', 'FAIL']: print(f'  {b:8} {st(X[X.b == b])}')
    gap = [(X[(X.q == k) & (X.b == 'HEALTHY')].PEAK >= .5).mean() - (X[(X.q == k) & (X.b != 'HEALTHY')].PEAK >= .5).mean() for k in range(5) if (X[(X.q == k) & (X.b == 'HEALTHY')].shape[0] >= 8)]
    print(f'  HEALTHY minus others, P(>=50%) within ATRP quintile: mean {np.mean(gap) * 100:+.1f} pts over {len(gap)} quintiles ({" ".join(f"{v * 100:+.0f}" for v in gap)})')
