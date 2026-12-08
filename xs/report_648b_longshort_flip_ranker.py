"""Report 648b (Dec 7 2026, SECOND PASS declared after seeing the first pass was mis-built: raw bp let high-volatility names win mechanically, and pooling long+short mixed side composition; fixed BEFORE re-running: outcomes in ATR multiples R = net return / (ATR/close) at the flip bar, terciles WITHIN each side, no pooled cell, PASS = same sign train/test on BOTH sides and |t_test|>=2.5 on at least one side; first-pass log kept as report_648a_firstpass.log). Original declaration:
Report 648 (Dec 7 2026, Rey: 'I need a way to find a real signal and just have vector as the entry model... if we knew how to gate or rank the flips we could do long short'). DECLARED BEFORE RESULTS.
Frame: the vector is a TIMING model; a gate/rank must be a return predictor that exists independent of the flip and has a mechanism. Instead of mining features on flips (many null results 559-647), test a short fixed list of well-documented cross-sectional effects as ranks on DAILY flips, LONG on bull flips and SHORT on bear flips, vector-only exit, 4bp/side, next-open entry, 162 large caps 2017/18-2026-11 (lse_daily_pool + lse_daily_54).
Features (all point-in-time at the flip close) and the hypothesised sign for a LONG (mirrored for shorts): MOM12_1 close[i-21]/close[i-252]-1 (+, momentum); H52 close/52w high (+, nearness to high); RS3M 63d return minus universe mean that day (+, relative strength); VOL60 60d daily return std (-, low-vol anomaly); REV1M 21d return (-, short-term reversal); MKT share of universe above its 200d mean that day (+ for longs, - for shorts via mirror: trend regime aligned with the trade).
Method: signed score = feature*sign*side (higher = hypothesised better for either side). Tercile cuts from TRAIN 2019-21. Top minus bottom tercile of direction-adjusted net return, train | test (2018+2022+), month-clustered t on test, by side and pooled, by era. First the baseline: raw long and short flip returns by era. 6 features x 3 (long, short, pooled) = 18 cells, so PASS = same sign train/test, pooled |t_test|>=2.5 AND both sides same sign. Nothing fitted."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
P = pd.concat([pd.read_parquet(SP + 'lse_daily_pool.parquet'), pd.read_parquet(SP + 'lse_daily_54.parquet')]); P['ts'] = pd.to_datetime(P.ts).dt.tz_localize(None) if pd.to_datetime(P.ts).dt.tz is not None else pd.to_datetime(P.ts)
P = P.drop_duplicates(['symbol', 'ts']).sort_values(['symbol', 'ts']); C = P.pivot(index='ts', columns='symbol', values='close'); C = C[C.index.dayofweek < 5]
ret63 = C.pct_change(63); RS = ret63.sub(ret63.mean(axis=1), axis=0); MKT = (C > C.rolling(200).mean()).where(C.notna()).mean(axis=1)
rows = []
for tk, q in P.groupby('symbol'):
    q = q.set_index('ts')[['open', 'high', 'low', 'close', 'volume']].dropna(subset=['close'])
    if len(q) < 400 or q.close.iat[-1] < 3: continue
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); op = q.open.values; cl = q.close.values; hi = q.high.values; n = len(q); idx = q.index
    r1 = pd.Series(cl, index=idx).pct_change(); vol60 = r1.rolling(60).std().values; h52 = pd.Series(hi, index=idx).rolling(252).max().values
    for side in (1, -1):
        for i in np.where((reg[1:] == side) & (reg[:-1] != side))[0] + 1:
            if i < 260 or i + 2 >= n: continue
            e = op[i + 1]; x = None
            for j in range(i + 1, n):
                if reg[j] != side: x = op[j + 1] if j + 1 < n else None; break
            if x is None: continue
            rows.append(dict(tk=tk, t=idx[i], side=side, atrp=a[i] / cl[i], ret=(side * (x / e - 1) - 0.0004) / (a[i] / cl[i]), MOM12_1=cl[i - 21] / cl[i - 252] - 1, H52=cl[i] / h52[i], RS3M=RS[tk].get(idx[i], np.nan), VOL60=vol60[i], REV1M=cl[i] / cl[i - 21] - 1, MKT=MKT.get(idx[i], np.nan)))
E = pd.DataFrame(rows); E.to_pickle(SP + 'e648b.pkl'); yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
print(f'names {E.tk.nunique()} events {len(E)} (long {int((E.side==1).sum())}, short {int((E.side==-1).sum())})')
print('BASELINE mean R (ATR multiples, net) per trade by era: ' + ' | '.join(f'{e}: long {E[(E.side==1)&(E.era==e)].ret.mean():+.2f} (n {int(((E.side==1)&(E.era==e)).sum())}) short {E[(E.side==-1)&(E.era==e)].ret.mean():+.2f} (n {int(((E.side==-1)&(E.era==e)).sum())})' for e in ('18', '19-21', '22-23', '24-26')))
print(f'ALL: long {E[E.side==1].ret.mean():+.2f}R median {E[E.side==1].ret.median():+.2f} win {(E[E.side==1].ret>0).mean()*100:.0f}% | short {E[E.side==-1].ret.mean():+.2f}R median {E[E.side==-1].ret.median():+.2f} win {(E[E.side==-1].ret>0).mean()*100:.0f}%')
SIGN = dict(MOM12_1=1, H52=1, RS3M=1, VOL60=-1, REV1M=-1, MKT=1)
def tcl(A, B):
    if len(A) < 40 or len(B) < 40: return np.nan
    m1, m0 = A.ret.mean(), B.ret.mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(a=(x.s == 1).sum(), b=(x.s == -1).sum(), sa=(x.ret[x.s == 1] - m1).sum(), sb=(x.ret[x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
res = {}
print('\nTop minus bottom tercile of signed score (higher = hypothesised better) WITHIN side, mean R: train | test [t]')
for f, sg in SIGN.items():
    E['sc'] = E[f] * sg * E.side; line = []
    for nm, sel in (('LONG', E.side == 1), ('SHORT', E.side == -1)):
        S = E[sel].dropna(subset=['sc']); q = S[S.split == 'train'].sc.quantile([1 / 3, 2 / 3]).values; c = []; r = {}
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A = z[z.sc >= q[1]]; B = z[z.sc <= q[0]]; d = (A.ret.mean() - B.ret.mean()); t = tcl(A, B); r[sp] = (d, t); c.append(f'{d:+6.2f}' + (f' [{t:+.1f}]' if sp == 'test' else ''))
        res[(f, nm)] = r; line.append(f'{nm}: ' + ' | '.join(c))
    print(f'  {f:7s} ' + '   '.join(line))
print('\nPASS? (same sign train/test on BOTH sides, |t_test|>=2.5 on at least one side)')
for f in SIGN:
    l = res[(f, 'LONG')]; s_ = res[(f, 'SHORT')]
    ok = all(np.sign(r['train'][0]) == np.sign(r['test'][0]) for r in (l, s_)) and max(abs(l['test'][1]), abs(s_['test'][1])) >= 2.5
    print(f'  {f:7s} {"PASS" if ok else "no"}')
print('\nBy era, top minus bottom tercile within side (R): long | short')
for f in SIGN:
    c = []
    for sd in (1, -1):
        S = E[E.side == sd].assign(s=E[E.side == sd][f] * SIGN[f] * sd).dropna(subset=['s']); c.append(' '.join(f"{e} {(lambda z: z[z.s>=z.s.quantile(2/3)].ret.mean()-z[z.s<=z.s.quantile(1/3)].ret.mean())(S[S.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26')))
    print(f'  {f:7s} {c[0]}  |  {c[1]}')
