"""883: month-end London-fix hedge flow (probably-profitable hypothesis) + paired with vector flips (IDEOLOGY 883)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from zoneinfo import ZoneInfo
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
D6 = pd.read_pickle(S + 'daily660.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl')
cl = lambda z: z.rename(columns=str.lower).close.pipe(lambda s: s[~s.index.duplicated()].sort_index().set_axis(pd.to_datetime(s[~s.index.duplicated()].sort_index().index).normalize()))
spy, acwx = cl(D6['SPY']), cl(FR['ACWX']); px = pd.concat([spy.rename('spy'), acwx.rename('acwx')], axis=1).dropna()
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt); n['day'] = pd.to_datetime(n.day).dt.normalize()
tdays = pd.DatetimeIndex(sorted(set(n.day) | set(px.index))); tdays = tdays[tdays >= '2017-06-01']
mon = pd.Series(tdays, index=tdays).groupby(tdays.to_period('M'))
EV = []
for m, s in mon:
    if len(s) < 10: continue
    ld = s.iloc[-1]; ld1 = s.iloc[-2]; prev_end = tdays[tdays < s.iloc[0]]
    if not len(prev_end): continue
    p0 = px[px.index <= prev_end[-1]].iloc[-1]; p1 = px[px.index <= ld1].iloc[-1]
    if px.index[px.index <= ld1][-1] != ld1: continue
    fix = pd.Timestamp(f"{ld:%Y-%m-%d} 16:00", tz=ZoneInfo('Europe/London')).tz_convert(ZoneInfo('America/New_York')).tz_localize(None)
    EV.append(dict(m=str(m), ld=ld, ld1=ld1, fix=fix, rel=(p1.spy / p0.spy - 1) - (p1.acwx / p0.acwx - 1), spym=p1.spy / p0.spy - 1))
E = pd.DataFrame(EV); E['yr'] = E.ld.dt.year
E['era'] = np.select([E.yr <= 2019, E.yr <= 2021, E.yr <= 2023], ['17-19', '20-21', '22-23'], '24-26'); E['split'] = np.where(E.yr.between(2019, 2021), 'train', 'test')
E['relt'] = [np.nan if i < 12 else (0 if r <= E.rel.iloc[max(0, i - 36):i].quantile(1 / 3) else 2 if r >= E.rel.iloc[max(0, i - 36):i].quantile(2 / 3) else 1) for i, r in enumerate(E.rel)]
nb = n.set_index('dt').sort_index()
def nq_move(day, a, b):
    x = nb[(nb.day == day)]; x = x[(x.index >= a) & (x.index < b)]
    if len(x) < 3 or x.roll.any(): return np.nan
    return x.close.iat[-1] - x.open.iat[0]
for k, r in E.iterrows():
    d = r.ld; o = d + pd.Timedelta('9h30min'); c = d + pd.Timedelta('16h'); f = r.fix; d1 = r.ld1
    E.loc[k, 'nq_open_fix'] = nq_move(d, o, f); E.loc[k, 'nq_fix_close'] = nq_move(d, f, c); E.loc[k, 'nq_ld1'] = nq_move(d1, d1 + pd.Timedelta('9h30min'), d1 + pd.Timedelta('16h'))
    E.loc[k, 'fix_et'] = f.strftime('%H:%M')
print(f"month-ends {len(E)} ({E.ld.min():%Y-%m} .. {E.ld.max():%Y-%m}); fix at 11:00 ET in {(E.fix_et == '11:00').mean():.0%}, 12:00 ET in {(E.fix_et == '12:00').mean():.0%} | REL median {E.rel.median():+.2%}, sd {E.rel.std():.2%}")
print("\n(P1) FLOW CHECK - NQ points per contract (sign rule = short if REL > 0, long if REL < 0)")
for col, lab in (('nq_open_fix', 'LD 09:30 -> fix'), ('nq_fix_close', 'LD fix -> close'), ('nq_ld1', 'LD-1 whole session')):
    for sig in ('rel', 'spym'):
        X = E.dropna(subset=[col]); pnl = -np.sign(X[sig]) * X[col]; X = X.assign(p=pnl)
        t = pnl.mean() / (pnl.std() / np.sqrt(len(pnl))); terc = X.groupby('relt')[col].mean() if sig == 'rel' else None
        print(f"  {lab:20s} by {sig:4s}: rule {pnl.mean():+6.1f} pts/event (t {t:+.2f}, n {len(X)}, win {(pnl > 0).mean():.0%}) | train {X[X.split == 'train'].p.mean():+.1f} test {X[X.split == 'test'].p.mean():+.1f} | "
              + ' '.join(f"{e} {g.p.mean():+.1f}" for e, g in X.groupby('era')) + (f" | raw move by REL tercile low/mid/high {' / '.join(f'{v:+.1f}' for v in terc.values)}" if terc is not None else ''))
print("  by year (LD 09:30 -> fix, REL rule): " + ' '.join(f"{y} {g.p.mean():+.0f}" for y, g in E.dropna(subset=['nq_open_fix']).assign(p=lambda x: -np.sign(x.rel) * x.nq_open_fix).groupby('yr')))
# (P2) NQ 15m vector flips
b = n.set_index('dt'); g = b.groupby([b.index.normalize(), pd.Grouper(freq='15min', origin='start_day', offset='9h30min')])
q = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), roll=('roll', 'max')).dropna(subset=['close']); q.index = q.index.get_level_values(1)
reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); reg = np.asarray(reg)
c = q.close.values; day = q.index.normalize().values; last = np.r_[day[1:] != day[:-1], True]; rows = []
for i in range(201, len(q)):
    s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
    if not s or last[i] or q.roll.iat[i]: continue
    j = i + 1
    while j < len(q) and reg[j] == reg[i] and not last[j] and day[j] == day[i]: j += 1
    if j >= len(q) or day[j] != day[i]: continue
    rows.append(dict(t=q.index[i], end=q.index[i] + pd.Timedelta('15min'), side=s, pts=s * (c[j] - c[i]) - .75))
T = pd.DataFrame(rows); T['day'] = T.t.dt.normalize(); T = T[T.day >= E.ld.min() - pd.Timedelta('40D')]
Em = E.set_index('ld'); T['isld'] = T.day.isin(Em.index); T['yr'] = T.t.dt.year; T['split'] = np.where(T.yr.between(2019, 2021), 'train', 'test')
fixmap = {d: Em.fix[d] for d in Em.index}; T['inwin'] = [(e.hour * 60 + e.minute >= 9 * 60 + 45) and (e <= fixmap.get(dd, dd + pd.Timedelta('11h'))) for e, dd in zip(T.end, T.day)]
W = T[T.inwin].copy(); W['rel'] = W.day.map(Em.rel); W['state'] = np.where(~W.isld, 'other days', np.where(W.side == -np.sign(W.rel), 'LD ALIGNED with flow', 'LD AGAINST flow'))
print("\n(P2) NQ 15m vector flips, signal bar closing 09:45 -> fix (11:00 ET on other days), points per contract to the vector exit")
for st in ['LD ALIGNED with flow', 'LD AGAINST flow', 'other days']:
    x = W[W.state == st]
    print(f"  {st:22s} n {len(x):5d} {x.pts.mean():+6.2f} pts | win {(x.pts > 0).mean():.0%} | train {x[x.split == 'train'].pts.mean():+.2f} test {x[x.split == 'test'].pts.mean():+.2f} | longs {x[x.side == 1].pts.mean():+.2f} shorts {x[x.side == -1].pts.mean():+.2f}")
# (P3) stocks
A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; A = A[A.book == 'lc'].copy(); A['t'] = pd.to_datetime(A.t); A['day'] = A.t.dt.normalize(); A['net'] = A.pnl - .0002
A['isld'] = A.day.isin(Em.index); A['fixd'] = A.day.map(Em.fix); A['pre'] = np.where(A.isld, A.t + pd.Timedelta('15min') <= A.fixd, (A.t.dt.hour * 60 + A.t.dt.minute) < 11 * 60)
A['rel'] = A.day.map(Em.rel); A['yr'] = A.t.dt.year; A['split'] = np.where(A.yr.between(2019, 2021), 'train', 'test')
print("\n(P3) large-cap vector flips entering before the fix (other days: before 11:00 ET), net to the vector exit")
for tf in ('15m', '1h'):
    for side, lab in ((1, 'bull'), (-1, 'bear')):
        x = A[(A.tf == tf) & (A.side == side) & A.pre & (A.day >= E.ld.min())]
        for st, m_ in (('LD, flow buys (REL < 0)', x.isld & (x.rel < 0)), ('LD, flow sells (REL > 0)', x.isld & (x.rel > 0)), ('other days', ~x.isld)):
            y = x[m_]; print(f"  {tf} {lab} {st:26s} n {len(y):6d} {y.net.mean():+.2%} | win {(y.net > 0).mean():.0%} | train {y[y.split == 'train'].net.mean():+.2%} test {y[y.split == 'test'].net.mean():+.2%}")
E.to_pickle('/home/claude/data883/events883.pkl')
