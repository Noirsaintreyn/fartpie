"""Report 650 (declared in IDEOLOGY.md 650)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
P = pd.concat([pd.read_parquet(SP + 'lse_daily_pool.parquet'), pd.read_parquet(SP + 'lse_daily_54.parquet')]); P['ts'] = pd.to_datetime(P.ts); P['ts'] = P.ts.dt.tz_localize(None) if P.ts.dt.tz is not None else P.ts
P = P.drop_duplicates(['symbol', 'ts']).sort_values(['symbol', 'ts']); rows = []
for tk, q in P.groupby('symbol'):
    q = q.set_index('ts')[['open', 'high', 'low', 'close']].dropna(subset=['close'])
    if len(q) < 400 or q.close.iat[-1] < 3: continue
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); op = q.open.values; cl = q.close.values; hi = q.high.values; lo = q.low.values; n = len(q); idx = q.index
    w = q.resample('W-FRI').agg(dict(open='first', high='max', low='min', close='last')).dropna(); wr = np.asarray(run_state_machine(w[['high', 'low', 'close']])[0]); WK = pd.Series(wr, index=w.index).shift(1).reindex(idx, method='ffill').values
    sma = pd.Series(cl, index=idx).rolling(200).mean().values
    for side in (1, -1):
        for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
            if i < 260 or i + 2 >= n: continue
            e = op[i + 1]; x = None
            for j in range(i + 1, n):
                if reg[j] != side: x = op[j + 1] if j + 1 < n else None; break
            if x is None: continue
            k = i - 1
            while k > 0 and reg[k] == -side: k -= 1
            seg = slice(k + 1, i + 1)  # prior opposite run
            ext = (lo[seg].min() if side == 1 else hi[seg].max()); bar = (np.argmin(lo[seg]) if side == 1 else np.argmax(hi[seg])); bars = max(i - (k + 1 + bar), 1)
            move = side * (cl[i] - ext) / a[i]
            ext60 = lo[i - 59:i + 1].min() if side == 1 else hi[i - 59:i + 1].max()
            rows.append(dict(tk=tk, t=idx[i], side=side, ret=(side * (x / e - 1) - 0.0004) / (a[i] / cl[i]), SPEED=move / bars, DIST=side * (cl[i] - ext60) / a[i], TREND=side * (cl[i] / sma[i] - 1) / (a[i] / cl[i]), WK=side * WK[i] if WK[i] == WK[i] else np.nan))
E = pd.DataFrame(rows); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
print(f'events {len(E)}  long {int((E.side==1).sum())} short {int((E.side==-1).sum())}')
def tcl(A, B):
    m1, m0 = A.ret.mean(), B.ret.mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x.ret[x.s == 1] - m1).sum(), sb=(x.ret[x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
SG = dict(SPEED=-1, DIST=-1, TREND=1)
print('Top minus bottom tercile of signed score (higher = hypothesised better), mean R diff: train | test [t] | era diffs')
for f, sg in list(SG.items()) + [('WK', 1)]:
    for nm, sd in (('LONG', 1), ('SHORT', -1)):
        S = E[E.side == sd].dropna(subset=[f]).copy(); S['sc'] = S[f] * sg
        if f == 'WK':
            out = []
            for sp in ('train', 'test'):
                z = S[S.split == sp]; A = z[z.sc > 0]; B = z[z.sc < 0]; out.append(f'{sp} aligned {A.ret.mean():+.2f} (n {len(A)}) vs against {B.ret.mean():+.2f} (n {len(B)}) diff {A.ret.mean()-B.ret.mean():+.2f}' + (f' [t {tcl(A, B):+.1f}]' if sp == 'test' else ''))
            print(f'  {f:6s} {nm}: ' + ' | '.join(out)); continue
        q = S[S.split == 'train'].sc.quantile([1 / 3, 2 / 3]).values; out = []
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A = z[z.sc >= q[1]]; B = z[z.sc <= q[0]]; out.append(f'{sp} {A.ret.mean()-B.ret.mean():+.2f}' + (f' [t {tcl(A, B):+.1f}]' if sp == 'test' else ''))
        ers = ' '.join(f"{e} {(lambda z: z[z.sc>=q[1]].ret.mean()-z[z.sc<=q[0]].ret.mean())(S[S.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26'))
        print(f'  {f:6s} {nm}: ' + ' | '.join(out) + '   ' + ers)
print('Raw terciles LONG mean R (test) low/mid/high of each raw feature (unsigned):')
for f in ('SPEED', 'DIST', 'TREND'):
    S = E[(E.side == 1) & (E.split == 'test')].dropna(subset=[f]); qq = E[(E.side == 1) & (E.split == 'train')][f].quantile([1 / 3, 2 / 3]).values
    print(f'  {f}: low {S[S[f]<=qq[0]].ret.mean():+.2f} mid {S[(S[f]>qq[0])&(S[f]<qq[1])].ret.mean():+.2f} high {S[S[f]>=qq[1]].ret.mean():+.2f}  (cuts {qq[0]:.2f},{qq[1]:.2f})')
E.to_pickle(SP + 'e650.pkl')
