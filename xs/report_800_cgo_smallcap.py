"""800: capital gains overhang (798's CGO) on the sub-$5 daily-flip book. Declared in IDEOLOGY.md before results."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
DD = '/home/claude/data772/'; D = pd.read_pickle(DD + 'daily.pkl'); A = pd.read_pickle(DD + 'flips772.pkl'); REF = json.load(open('daily_base5_ref.json')); K = 8
feat = {}
for tk in A.tk.unique():
    q = D[tk]; q = q[~q.index.duplicated()].dropna(subset=['close']); q = q[q.close > 0]
    sp = q['stock splits'].fillna(0).values; fac = np.ones(len(q)); f = 1.0
    for k in range(len(q) - 1, -1, -1):
        fac[k] = f
        if sp[k] > 0: f *= sp[k]
    ca = pd.Series(q.close.values * fac, q.index); va = pd.Series(q.volume.values.astype(float) / fac, q.index)
    V = (0.008 * va / va.rolling(250, min_periods=120).mean().shift(1)).clip(upper=.2).fillna(0).values; p = ca.values; rp = np.empty(len(p)); rp[0] = p[0]
    for i in range(1, len(p)): rp[i] = V[i] * p[i] + (1 - V[i]) * rp[i - 1]
    cg = pd.Series(p / rp - 1, q.index); cg[:250] = np.nan
    vw = ca / ((ca * va).rolling(250, min_periods=200).sum() / va.rolling(250, min_periods=200).sum()) - 1
    feat[tk] = (q.index.values, cg.values, vw.values)
def at(tk, d, k):
    ix, *vals = feat[tk]; p = np.searchsorted(ix, np.datetime64(pd.Timestamp(d).normalize()), 'left') - 1
    return vals[k][p] if p >= 0 else np.nan
A['CGO'] = [at(t, d, 0) for t, d in zip(A.tk, A.d)]; A['VWD'] = [at(t, d, 1) for t, d in zip(A.tk, A.d)]
yr = A.d.dt.year
for f in ('CGO', 'VWD'):
    q1, q2 = A[yr <= 2021][f].dropna().quantile([1 / 3, 2 / 3]); A[f + 'T'] = np.select([A[f] < q1, A[f] > q2], [0, 2], 1); A.loc[A[f].isna(), f + 'T'] = -1
    print(f"{f}: cuts (2019-21) {q1:+.1%} / {q2:+.1%}; coverage {A[f].notna().mean():.0%}; median all {A[f].median():+.1%}")
def st(x):
    if len(x) == 0: return 'n 0'
    e = ' '.join(f"{k} {x[x.era == k].ret.mean():+.1%}({(x.era == k).sum()})" for k in ['19-21', '22-23', '24-26'])
    return f"n {len(x):4d} mean {x.ret.mean():+6.1%} med {x.ret.median():+6.1%} win {(x.ret > 0).mean():.0%} P(pk>=100%) {(x.peak >= 1).mean():5.1%} P(pk>=30%) {(x.peak >= .3).mean():5.1%} | {e}"
G = A[A.sc >= REF['cut']].copy(); lo, hi = G.ret.quantile([.01, .99]); G['rw'] = G.ret.clip(lo, hi)
for nm, S in (('ALL gated sub-$5 flips', A), ("GROUP (the book's flips)", G)):
    print(f"\n{nm}")
    for f in ('CGO', 'VWD'):
        for k, lab in ((0, 'LOW (under water)'), (1, 'MID'), (2, 'HIGH (in profit)'), (-1, 'no history')):
            s = S[S[f + 'T'] == k]
            if len(s): print(f"  {f} {lab:18s} {st(s)}")
bd = pd.bdate_range('2019-01-01', A.x.max())
def book(skip=None):
    T = G if skip is None else G[~skip.loc[G.index]]
    T = T.sort_values(['d', 'sc'], ascending=[True, False]); op = []; pnl = {}; n = 0
    for d, x, r in zip(T.d, T.x, T.rw):
        op = [o for o in op if o > d]
        if len(op) >= K: continue
        op.append(x); n += 1; pnl[x] = pnl.get(x, 0) + r / K
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:30s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
rb, nb = book(); print('\nBOOKS (8 slots, score order)'); print(fmt('BASE', rb, nb))
for nm, m in (('A skip CGO bottom third', A.CGOT == 0), ('B skip CGO top third', A.CGOT == 2), ('(info) skip VWD bottom third', A.VWDT == 0), ('(info) skip VWD top third', A.VWDT == 2)):
    r, n = book(m); ok, ne, p = verdict(r, rb, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
A.to_pickle(DD + 'a800.pkl')
