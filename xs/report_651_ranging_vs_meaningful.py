"""Report 651 (declared in IDEOLOGY.md 651)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
P = pd.concat([pd.read_parquet(SP + 'lse_daily_pool.parquet'), pd.read_parquet(SP + 'lse_daily_54.parquet')]); P['ts'] = pd.to_datetime(P.ts); P['ts'] = P.ts.dt.tz_localize(None) if P.ts.dt.tz is not None else P.ts
P = P.drop_duplicates(['symbol', 'ts']).sort_values(['symbol', 'ts']); rows = []
for tk, q in P.groupby('symbol'):
    q = q.set_index('ts')[['open', 'high', 'low', 'close']].dropna(subset=['close'])
    if len(q) < 400 or q.close.iat[-1] < 3: continue
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); op = q.open.values; cl = q.close.values; hi = q.high.values; lo = q.low.values; n = len(q); idx = q.index
    fl = np.r_[0, (reg[1:] != reg[:-1]).astype(int)]; cf = np.cumsum(fl)
    for side in (1, -1):
        for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
            if i < 260 or i + 2 >= n: continue
            e = op[i + 1]; x = None; mf = 0; ok = False
            for j in range(i + 1, n):
                mf = max(mf, side * (cl[j] - cl[i]) / a[i]) if reg[j] == side else mf
                if reg[j] != side: x = op[j + 1] if j + 1 < n else None; break
            if x is None: continue
            net = abs(cl[i] - cl[i - 20]); path = np.abs(np.diff(cl[i - 20:i + 1])).sum()
            rows.append(dict(tk=tk, t=idx[i], side=side, ret=(side * (x / e - 1) - 0.0004) / (a[i] / cl[i]), false=int(mf < 1), ER20=net / path if path > 0 else np.nan, NFLIP40=cf[i] - cf[i - 40], ATRC=a[i] / a[i - 60], RUNUP=(hi[i] - lo[i]) / a[i]))
E = pd.DataFrame(rows); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23', '24-26'][:0] or ['18', '19-21', '22-23'], '24-26')
print(f'events {len(E)}; false rate {E.false.mean()*100:.0f}%')
def tcl(A, B):
    m1, m0 = A.ret.mean(), B.ret.mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x.ret[x.s == 1] - m1).sum(), sb=(x.ret[x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
SG = dict(ER20=1, NFLIP40=-1, ATRC=1, RUNUP=1)
print('Top minus bottom tercile (higher = more trending/meaningful), mean R: train | test [t] | era diffs || false-rate top vs bottom (test)')
for f, sg in SG.items():
    for nm, sd in (('LONG', 1), ('SHORT', -1)):
        S = E[E.side == sd].dropna(subset=[f]).copy(); S['sc'] = S[f] * sg; q = S[S.split == 'train'].sc.quantile([1 / 3, 2 / 3]).values; out = []
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A = z[z.sc >= q[1]]; B = z[z.sc <= q[0]]; out.append(f'{sp} {A.ret.mean()-B.ret.mean():+.2f}' + (f' [t {tcl(A, B):+.1f}]' if sp == 'test' else ''))
        z = S[S.split == 'test']; A = z[z.sc >= q[1]]; B = z[z.sc <= q[0]]
        ers = ' '.join(f"{e} {(lambda z: z[z.sc>=q[1]].ret.mean()-z[z.sc<=q[0]].ret.mean())(S[S.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26'))
        print(f'  {f:8s} {nm}: ' + ' | '.join(out) + f'   {ers}  || false {A.false.mean()*100:.0f}% vs {B.false.mean()*100:.0f}%')
