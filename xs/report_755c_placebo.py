"""755c (post-hoc robustness of the 755b LIVE_SOFT pass, NOT a declared test): placebo drops and rule variants on the live book."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, COST
from report_735_rank_iv_vol_news import stats, ERA
from report_755_regime_switch import daily_reads, prior

S = pd.read_pickle(SP + 's755b.pkl'); D = pd.read_pickle(SP + 't713A.pkl'); OP, CL = D['OP'], D['CL']; RAW = pd.read_pickle(SP + 'daily660.pkl')
S['DISP'] = prior(daily_reads(RAW, sorted(S.tk.unique()))['DISP'].dropna(), S.entry.values)
allc = pd.DataFrame(CL).sort_index(); Dx = allc.index[allc.index >= S.entry.min()]; pos = {d: i for i, d in enumerate(Dx)}
PATH = []
for tk, e, x, r in zip(S.tk.values, S.entry.values, S.exit.values, S.ret.values):
    e, x = pd.Timestamp(e), pd.Timestamp(x); p0, p1 = OP[tk].get(e), OP[tk].get(x)
    if p0 is None or p1 is None or not p0 > 0: p0, p1 = 1.0, 1.0 + r
    d0, d1 = e.normalize(), x.normalize(); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
    path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
    rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
    ii = [pos[d] for d in rr.index if d in pos]; PATH.append((np.array(ii, int), rr.values[[d in pos for d in rr.index]]))
order = np.lexsort((S.tk.values, S.h1.values.astype(int), -S.RATIO.values, S.entry.values.astype('datetime64[ns]').astype(np.int64)))
E, X = S.entry.values.astype('datetime64[ns]'), S.exit.values.astype('datetime64[ns]')

def run(keep):
    out = np.zeros(len(Dx)); op = []
    for j in order:
        if not keep[j]: continue
        e = E[j]; op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(X[j]); ii, v = PATH[j]; np.add.at(out, ii, v / N)
    return pd.Series(out, index=Dx)

def row(nm, s):
    c, dd, sh = stats(s.values)
    return f"  {nm:16s} CAGR {c:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | " + ' '.join(f"{n} {stats(s[str(a):str(b)].values)[0]:+.1%}" for n, (a, b) in ERA)

h1 = S.h1.astype(bool).values; f15 = ~h1; rej = f15 & (S.RJ1 == 1).values; tr = (S.DISP == 1).values; rot = (S.DISP == 0).values
base = run(np.ones(len(S), bool)); soft = run(~(rej & tr))
print('755c post-hoc checks on the live book (same engine as 755b):')
print(row('LIVE', base)); print(row('LIVE_SOFT', soft))
print(row('DROP_ALL_REJ', run(~rej))); print(row('DROP_REJ_ROT', run(~(rej & rot))))
nd = int((rej & tr).sum()); g = np.random.default_rng(755); idx15 = np.where(f15)[0]; shs, cg = [], []
for _ in range(300 if len(sys.argv) < 2 else 0):
    k = np.ones(len(S), bool); k[g.choice(idx15, nd, replace=False)] = False; s = run(k); c, dd, sh = stats(s.values); shs.append(sh); cg.append(c)
shs, cg = np.array(shs), np.array(cg); c0, _, s0 = stats(soft.values)
if len(shs): print(f"  PLACEBO: drop {nd} random 15m-track candidates x300: Sharpe median {np.median(shs):.2f}, 90th {np.percentile(shs, 90):.2f}, 95th {np.percentile(shs, 95):.2f}; "
      f"CAGR median {np.median(cg):+.1%}, 90th {np.percentile(cg, 90):+.1%} | LIVE_SOFT Sharpe {s0:.2f} beats {np.mean(shs < s0):.0%} of placebos, CAGR {c0:+.1%} beats {np.mean(cg < c0):.0%}")
from report_735_rank_iv_vol_news import verdict
print('  verdicts (post-hoc variants are NOT declared looks):')
verdict({'LIVE': base, 'LIVE_SOFT': soft, 'DROP_ALL_REJ': run(~rej), 'DROP_REJ_ROT': run(~(rej & rot))}, 'LIVE', ['LIVE_SOFT', 'DROP_ALL_REJ', 'DROP_REJ_ROT'])
