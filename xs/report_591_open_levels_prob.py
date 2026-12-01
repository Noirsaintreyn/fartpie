"""Report 591 (Dec 1 2026): Rey: "they use OPEN states as targets or probabilities: the probability we reach a price based on previous waves, in a non-linear way" (Fractal-X 'Clusters: Percent Probable': levels marked open/closed, % to reach).
DECLARED BEFORE RESULTS.
A) The non-linear probability map itself: S(x | ATRP quintile) = P(peak >= x ATR) from the 1,504 sub-$5 daily flips (train 2019-21), evaluated OUT of sample (2022+) for calibration: predicted vs realised at x = 1,2,3,5,8,13 ATR (Fibonacci-spaced), and the Brier score vs the flat (no-ATRP) survival curve. Prediction: ATRP-conditioned S is better calibrated than the flat curve.
B) OPEN levels as magnets: an OPEN level = a prior daily pivot high (vector pivot length) above the flip close that no later high has traded through; CLOSED = already taken. For each flip take the NEAREST open pivot high above entry, distance d in ATR (0.5-8 ATR). hit = peak (before the vector exit) reaches it. Compare with the survival expectation S(d | ATRP quintile) at the SAME distance (train-fitted): excess = hit - S(d). Prediction (magnet): excess > 0, same sign train and test. Second reading: excess < 0 = resistance. Month-block bootstrap on the test pool.
C) Same for the nearest CLOSED (already-taken) pivot high above entry, as the control: closed levels should carry no pull (excess ~ 0).
Data: flips517.pkl, wide daily OHLCV, vector_pine PIVOT_LEN. Train 2019-21 / test 2022+ (2018 absent).
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import vector_pine as VP
from vector_pine import run_state_machine
PL = getattr(VP, 'PIVOT_LEN', 5)
S_ = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; f = pd.read_pickle(S_ + 'flips517.pkl'); f['d'] = pd.to_datetime(f.d); D = pd.read_pickle(S_ + 'wide_daily_ohlcv.pkl'); R = []
for tk, g in f.groupby('tk'):
    q = D.get(tk)
    if q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index); h = q.high.values; n = len(h)
    ph = [p for p in range(PL, n - PL) if h[p] == h[p - PL:p + PL + 1].max() and (h[p - PL:p + PL + 1] == h[p]).sum() == 1]                  # confirmed pivot highs
    for _, r in g.iterrows():
        if r.d not in q.index: continue
        i = q.index.get_loc(r.d); px = r.px; opn, cls = [], []
        for p in ph:
            if p + PL >= i: break                                                                        # confirmed before the flip day
            if h[p] <= px: continue
            (cls if h[p + 1:i + 1].max() >= h[p] else opn).append(h[p])
        rec = dict(yr=r.yr, ATRP=r.ATRP, PEAK=r.PEAK, mo=r.d.to_period('M'))
        for nm, L in (('o', opn), ('c', cls)):
            if L: lv = min(L); rec[nm + 'd'] = (lv / px - 1) / r.ATRP; rec[nm + 'hit'] = int(r.PEAK >= lv / px - 1)
        R.append(rec)
G = pd.DataFrame(R); G['PA'] = G.PEAK / G.ATRP; G['q'] = pd.qcut(G.ATRP, 5, labels=False, duplicates='drop'); tr = G[G.yr <= 2021]; qb = tr.ATRP.quantile([.2, .4, .6, .8]).values
G['q'] = np.searchsorted(qb, G.ATRP.values); XS = np.array([1, 2, 3, 5, 8, 13]); SRT = {k: np.sort(tr[np.searchsorted(qb, tr.ATRP.values) == k].PA.values) for k in range(5)}; ALL = np.sort(tr.PA.values)
def Sv(qs, x): qs = np.asarray(qs); x = np.broadcast_to(np.asarray(x, float), qs.shape); return np.array([1 - np.searchsorted(SRT[int(k)], v, 'left') / len(SRT[int(k)]) for k, v in zip(qs, x)])
flat = lambda x: 1 - np.searchsorted(ALL, x, 'left') / len(ALL)
for pre in ('o', 'c'):
    m = G[pre + 'd'].notna(); G.loc[m, pre + 'e'] = Sv(G.loc[m, 'q'].values, G.loc[m, pre + 'd'].values)
print('A) calibration of S(x | ATRP quintile), predicted (train) vs realised (test 2022+), P(peak >= x ATR)')
T = G[G.yr >= 2022]; bq = bf = 0
for x in XS:
    pr = Sv(T.q.values, x); y = (T.PA.values >= x).astype(float); fl = np.full(len(T), flat(x)); bq += ((pr - y) ** 2).mean(); bf += ((fl - y) ** 2).mean()
    print(f'  x={x:2d} ATR  predicted(by ATRP) {pr.mean() * 100:4.1f}%  flat {fl.mean() * 100:4.1f}%  realised {y.mean() * 100:4.1f}%   by quintile realised ' + ' '.join(f'{(T[T.q == k].PA >= x).mean() * 100:3.0f}' for k in range(5)) + ' | predicted ' + ' '.join(f'{Sv([k], x)[0] * 100:3.0f}' for k in range(5)))
print(f'  Brier sum over x: ATRP-conditioned {bq:.4f} vs flat {bf:.4f}  (lower is better)')
print('\nB/C) OPEN (never traded through) vs CLOSED prior pivot highs as targets: nearest level above entry, d in ATR, hit vs survival expectation at the same d')
rng = np.random.default_rng(591)
def exc(df, pre):
    df = df[df[pre + 'd'].between(.5, 8)]
    return (df[pre + 'hit'] - df[pre + 'e']).mean() if len(df) else np.nan
for pre, nm in (('o', 'OPEN'), ('c', 'CLOSED')):
    for era, m in (('train 2019-21', G.yr <= 2021), ('test 2022+', G.yr >= 2022)):
        X = G[m].dropna(subset=[pre + 'd']); X = X[X[pre + 'd'].between(.5, 8)]; e = exc(X, pre)
        byM = {k: v for k, v in X.groupby('mo')}; mos = list(byM); bs = [exc(pd.concat([byM[k] for k in rng.choice(mos, len(mos))]), pre) for _ in range(300)]
        print(f'  {nm:6} {era:14} n{len(X):4d} hit {X[pre + "hit"].mean() * 100:4.1f}% expected {X[pre + "e"].mean() * 100:4.1f}%  excess {e * 100:+5.1f} pts  CI [{np.percentile(bs, 2.5) * 100:+.1f}, {np.percentile(bs, 97.5) * 100:+.1f}]')
print('\nOPEN level, test 2022+, by distance (ATR): hit vs expected')
X = G[G.yr >= 2022].dropna(subset=['od'])
for lo, hi in ((.5, 1), (1, 2), (2, 3), (3, 5), (5, 8)):
    Z = X[X.od.between(lo, hi)]
    if len(Z) >= 8: print(f'  {lo}-{hi} ATR n{len(Z):4d} hit {Z.ohit.mean() * 100:4.1f}% expected {Z.oe.mean() * 100:4.1f}% excess {(Z.ohit - Z.oe).mean() * 100:+5.1f}')
