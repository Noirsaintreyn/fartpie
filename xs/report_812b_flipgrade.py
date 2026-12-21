"""812b: 808 conditions as a 5th flip-grade point (784 rule). Declared in IDEOLOGY.md before results."""

import sys, json, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, UP, bars15, clean
from report_713_dealer_learner import naive
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
from vector_pine import run_state_machine
C = pd.read_pickle('/home/claude/data772/f782.pkl'); yr = C.entry.dt.year
ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
# ---- frozen 779 flip grade
RAW = pd.read_pickle(SP + 'daily660.pkl'); HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
def har_x(z):
    gk = (0.5 * np.log(z.high / z.low) ** 2 - (2 * np.log(2) - 1) * np.log(z.close / z.open) ** 2).clip(lower=1e-8)
    f = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    return f / np.sqrt(gk.rolling(22).mean())
def yang_zhang(z, n=22):
    o = np.log(z.open / z.close.shift(1)); c = np.log(z.close / z.open); rs = np.log(z.high / z.close) * np.log(z.high / z.open) + np.log(z.low / z.close) * np.log(z.low / z.open)
    k = 0.34 / (1.34 + (n + 1) / (n - 1)); return np.sqrt((o.rolling(n).var() + k * c.rolling(n).var() + (1 - k) * rs.rolling(n).mean()) * 252)
def prior(s, ts):
    ix = s.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
C['HARX'] = np.nan; C['YZ'] = np.nan
for tk, g in C.groupby('tk'):
    if tk not in RAW: continue
    z = clean(RAW[tk]); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]
    C.loc[g.index, 'HARX'] = prior(har_x(z), g.entry.values); C.loc[g.index, 'YZ'] = prior(yang_zhang(z), g.entry.values)
SIDE = {'ATRP15': (0.004240, 'high'), 'RVOL15': (2.69, 'high'), 'HARX': (1.054, 'low'), 'YZ': (0.288, 'high')}
tr = C[yr <= 2021]
for f in SIDE:                                                           # recompute the 779 medians from 2019-21 (frozen rule, same data)
    md = float(tr[f].median()); fav = SIDE[f][1]; SIDE[f] = (md, fav)
    C['P_' + f] = np.where(C[f].isna(), np.nan, ((C[f] > md) if fav == 'high' else (C[f] <= md)).astype(float))
C['FG'] = C[['P_' + f for f in SIDE]].sum(axis=1, min_count=4)

import pickle
FL = pickle.load(open('/home/claude/data808/r810.pkl', 'rb'))['FL'].drop(columns='COUNT').reset_index(drop=True)
C = C.reset_index(drop=True); C = pd.concat([C, FL], axis=1)
S = pd.read_pickle('/home/claude/data772/s776.pkl').merge(C[['tk', 'entry', 'h1', 'FG'] + list(FL.columns)].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left')
def spread(X, g, hi, lo, a, b):
    m = X.entry.dt.year.between(a, b); return X[m & (g >= hi)].ret.mean() - X[m & (g <= lo)].ret.mean()
for nm, X in (('CANDIDATES (17,032)', C), ('TAKEN (3,751, info)', S)):
    print(f"\n{nm}: FG (3-4 minus 0-1) " + ' | '.join(f"{e} {spread(X, X.FG, 3, 1, a, b)*100:+.2f}pp" for e, a, b in ERAS))
    for c in FL.columns:
        g5 = X.FG + (X[c] == 1).astype(float)
        sp = [spread(X, g5, 4, 1, a, b) for _, a, b in ERAS]; base = [spread(X, X.FG, 3, 1, a, b) for _, a, b in ERAS]
        ok = sp[1] > base[1] and sp[2] > base[2]
        print(f"  {c:24s} FG5 (4-5 minus 0-1) " + ' | '.join(f"{e} {v*100:+.2f}" for (e, _, _), v in zip(ERAS, sp)) + f" -> {'BETTER (22-23 and 24-26)' if ok else 'not better'}")
