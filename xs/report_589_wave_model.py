"""Report 589 (Dec 1 2026): Rey: "we need to model it as waves: the vector is a median, price oscillates around it in waves, ATRP / volatility decides how big the wave can be; that is why the people who made it used wave theory." DECLARED BEFORE RESULTS.
Wave definition (from the vector itself, no fitting): the bear leg = from the high at the start of the vector's bear regime to the lowest low before the flip (wave 1, DOWN); the flip starts wave 2 (UP); its size = PEAK (max run-up before the vector exit).
W1 (size scales with volatility): if wave size = c x ATR, then PEAK/ATRP (peak in ATR multiples) is flat across ATRP quintiles. Prediction: median PEAK/ATRP varies < 25% across quintiles. Else wave size is not linear in ATRP.
W2 (wave theory's core claim, preferred ratios): the retracement R = (peak price - leg low)/(leg high - leg low) clusters at Fibonacci ratios {.382,.5,.618,.786,1,1.272,1.618}. Statistic: share of flips with R within +-3% (relative) of any ratio vs a null made by shuffling DOWN legs across flips inside the same ATRP quintile (1000 shuffles). Pass: share exceeds null p95 in train 2019-21 AND test 2022+ (both).
W3 (phase): entry position in the wave E = (flip close - leg low)/(leg high - leg low). Prediction: lower E (more room left in the wave) -> larger peak in ATR multiples. Spearman within ATRP quintiles, same sign train and test, |rho| >= .10 both.
Data: flips517.pkl (1,504 sub-$5 daily flips, 2019-2026-02), wide daily OHLCV, vector_pine state machine. Train 2019-21, test 2022+ (2018 absent).
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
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
        while j > 0 and reg[j] != 1: j -= 1                                             # j = last bull bar before this bear regime
        hi, lo = h[j + 1:i + 1].max(), l[j + 1:i + 1].min()
        if hi <= lo: continue
        pk = r.px * (1 + r.PEAK); R.append(dict(yr=r.yr, ATRP=r.ATRP, PEAK=r.PEAK, DOWN=hi - lo, DOWNp=(hi - lo) / r.px, E=(r.px - lo) / (hi - lo), RET=(pk - lo) / (hi - lo), PA=r.PEAK / r.ATRP))
G = pd.DataFrame(R); G['q'] = pd.qcut(G.ATRP, 5, labels=False); print(f'flips with a measurable bear leg {len(G)} of {len(f)}')
print('\nW1: peak in ATR multiples (PEAK/ATRP) by ATRP quintile (all eras): median | mean | P(peak>=50%)')
for k in range(5): x = G[G.q == k]; print(f'  Q{k + 1} ATRP {x.ATRP.median():.3f}  n{len(x):4d}  median PA {x.PA.median():5.1f}  mean PA {x.PA.mean():6.1f}  median PEAK {x.PEAK.median() * 100:5.1f}%  P(>=50%) {(x.PEAK >= .5).mean() * 100:4.1f}%')
md = [G[G.q == k].PA.median() for k in range(5)]; print(f'  median PA spread across quintiles: {(max(md) - min(md)) / np.mean(md) * 100:.0f}% of the mean (W1 prediction <25%)')
FIB = np.array([.382, .5, .618, .786, 1, 1.272, 1.618]); near = lambda v: (np.abs(v[:, None] / FIB[None, :] - 1) <= .03).any(axis=1)
print('\nW2: share of flips whose peak retracement R sits within +-3% of a Fibonacci ratio (null = DOWN legs shuffled inside ATRP quintile)')
rng = np.random.default_rng(589)
for nm, m in (('train 2019-21', G.yr <= 2021), ('test 2022+', G.yr >= 2022)):
    X = G[m].reset_index(drop=True); lo_ = X.PEAK.values; obs = near(X.RET.values).mean()
    # R = (px*(1+PEAK) - low)/DOWN with px-low = E*DOWN  ->  R = E + px*PEAK/DOWN ; shuffle DOWN legs (and their E) among flips in the same quintile
    px_peak = (X.RET - X.E) * X.DOWN; nulls = []
    for _ in range(1000):
        Y = X.copy(); idx = np.arange(len(X))
        for k in range(5):
            w = np.where(X.q == k)[0]; p = rng.permutation(w); Y.loc[w, 'DOWN'] = X.DOWN.values[p]; Y.loc[w, 'E'] = X.E.values[p]
        nulls.append(near((Y.E + px_peak / Y.DOWN).values).mean())
    print(f'  {nm:14} n{len(X):4d}  observed {obs * 100:4.1f}%  null mean {np.mean(nulls) * 100:4.1f}%  null p95 {np.percentile(nulls, 95) * 100:4.1f}%  p(obs>=null) {(np.array(nulls) >= obs).mean():.3f}')
print('\nW3: phase E (entry position in the bear wave) vs peak in ATR multiples, Spearman within ATRP quintile (mean of the 5)')
for nm, m in (('train 2019-21', G.yr <= 2021), ('test 2022+', G.yr >= 2022)):
    X = G[m]; rr = [spearmanr(X[X.q == k].E, X[X.q == k].PA)[0] for k in range(5)]; rd = [spearmanr(X[X.q == k].DOWNp, X[X.q == k].PA)[0] for k in range(5)]
    print(f'  {nm:14} E vs PA rho {np.mean(rr):+.3f} (by quintile {" ".join(f"{v:+.2f}" for v in rr)}) | leg size DOWN/price vs PA rho {np.mean(rd):+.3f}')
print('\nE (entry phase) terciles on train cuts, 2022+: reach +50% / median PEAK')
cut = G[G.yr <= 2021].E.quantile([1 / 3, 2 / 3]).values; T = G[G.yr >= 2022]
for nm, x in (('E low (near the wave low)', T[T.E <= cut[0]]), ('E mid', T[(T.E > cut[0]) & (T.E <= cut[1])]), ('E high (far off the low)', T[T.E > cut[1]])): print(f'  {nm:26} n{len(x):4d}  P(>=50%) {(x.PEAK >= .5).mean() * 100:4.1f}%  median PEAK {x.PEAK.median() * 100:5.1f}%  median PA {x.PA.median():5.1f}')
