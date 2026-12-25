"""884: month-end flow as a size gate on NQ 15m vector flips - (A) all-RTH flip book, (B) prop NY AM leg in the LucidFlex sim (IDEOLOGY 884)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '/home/claude/wt_main')
E = pd.read_pickle('/home/claude/data883/events883c.pkl').reset_index(drop=True)
E['mag'] = [np.nan if i < 12 else int(abs(v) >= E.rel_ACWX.abs().iloc[max(0, i - 36):i].quantile(2 / 3)) for i, v in enumerate(E.rel_ACWX)]; E['qe'] = E.ld.dt.month.isin([3, 6, 9, 12])
Em = E.set_index('ld')
GATES = {'BASE': (1, 1, None), 'G1 al x1.5': (1.5, 1, None), 'G2 al x2': (2, 1, None), 'G3 al x1.5 / ag x.5': (1.5, .5, None), 'G4 al x2 / ag x0': (2, 0, None),
         'G5 G3 big |REL| only': (1.5, .5, 'big'), 'G6 G3, am leg not at QE': (1.5, .5, 'noqe')}
def mult(day, t_end, side, gate):
    al, ag, cond = GATES[gate]
    if day not in Em.index: return 1.0
    r = Em.loc[day]; pm = t_end > r.fix; sig = r.rel_ACWX if pm else r.spym
    if not sig == sig: return 1.0
    if cond == 'big' and r.mag != 1: return 1.0
    if cond == 'noqe' and (not pm) and r.qe: return 1.0
    return al if side == -np.sign(sig) else ag
# (A) all-RTH NQ 15m vector book
import expmove as EM
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt)
b = n.set_index('dt'); g = b.groupby([b.index.normalize(), pd.Grouper(freq='15min', origin='start_day', offset='9h30min')])
q = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), roll=('roll', 'max')).dropna(subset=['close']); q.index = q.index.get_level_values(1)
reg = np.asarray(EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q))))[0])
c = q.close.values; day = q.index.normalize().values; last = np.r_[day[1:] != day[:-1], True]; rows = []
for i in range(201, len(q)):
    s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
    if not s or last[i] or q.roll.iat[i]: continue
    j = i + 1
    while j < len(q) and reg[j] == reg[i] and not last[j] and day[j] == day[i]: j += 1
    if j >= len(q) or day[j] != day[i]: continue
    rows.append(dict(day=pd.Timestamp(day[i]), end=q.index[i] + pd.Timedelta('15min'), side=s, pts=s * (c[j] - c[i]) - .75))
T = pd.DataFrame(rows); T = T[T.day >= '2014-01-01']; T['yr'] = T.day.dt.year
T['era'] = np.select([T.yr <= 2017, T.yr == 2018, T.yr <= 2021, T.yr <= 2023], ['14-17', 'test 2018', 'train 19-21', 'test 22-23'], 'test 24-26')
print(f"(A) NQ 15m vector book, all RTH flips both ways, flat 16:00: {len(T):,} flips {T.day.min():%Y-%m} .. {T.day.max():%Y-%m}; month-end flips {T.day.isin(Em.index).sum()}")
print("    gate                       pts/yr (1-lot base) | daily Sharpe | max DD pts | LD flips aligned/against | " + ' | '.join(['14-17', 'test 2018', 'train 19-21', 'test 22-23', 'test 24-26']) + ' (pts/yr)')
for gname in GATES:
    m = np.array([mult(d, e, s, gname) for d, e, s in zip(T.day, T.end, T.side)]); p = T.pts.values * m; D = pd.Series(p).groupby(T.day.values).sum()
    D = D.reindex(pd.bdate_range(T.day.min(), T.day.max()), fill_value=0); eq = D.cumsum(); dd = (eq - eq.cummax()).min(); yrs = len(D) / 252
    ld = T.day.isin(Em.index).values; al = ld & (m > 1); ag = ld & (m < 1) if gname != 'BASE' else ld & False
    print(f"    {gname:26s} {p.sum() / yrs:+8.0f} | {D.mean() / D.std() * np.sqrt(252):5.2f} | {dd:8.0f} | {al.sum():3d} ({T.pts.values[al].mean() if al.any() else np.nan:+.1f}) / {ag.sum():3d} ({T.pts.values[ag].mean() if ag.any() else np.nan:+.1f}) | "
          + ' | '.join(f"{pd.Series(p)[(T.era == e).values].sum() / max(1, T[T.era == e].yr.nunique()):+.0f}" for e in ['14-17', 'test 2018', 'train 19-21', 'test 22-23', 'test 24-26']))
# (B) prop sim
src = open('xs/report_866_double_boost.py').read(); pre = src[:src.index('L = pd.DataFrame(rows)')]
pre = pre.replace("rows.append(dict(mode=mode, day=dts, st=st, side=s, pts=pts))", "rows.append(dict(mode=mode, day=dts, st=st, side=s, pts=pts, end=pd.Timestamp(endB[i])))")
pre = pre.replace("tr.append((pts, min(0.0, mae) - COST, st))", "tr.append((pts, min(0.0, mae) - COST, (s, pd.Timestamp(endB[i]))))")
exec(pre)
def with_gate(Tl, gname): return {d: [(p, m_, mult(pd.Timestamp(d).normalize(), info[1], info[0], gname)) for p, m_, info in tr] for d, tr in Tl.items()}
EE = ('train 19-21', 'test 2018', 'test 22-25', '2026')
for mode in ('ALGO', 'VECTOR'):
    size = 5; print(f"\n(B) PROP ===== NY AM vector leg, {mode} exits, base {size} MNQ (LD trades in the leg: {sum(1 for d in legs[mode] if pd.Timestamp(d).normalize() in Em.index)} days)")
    for gname in ('BASE', 'G1 al x1.5', 'G2 al x2', 'G3 al x1.5 / ag x.5', 'G4 al x2 / ag x0', 'G6 G3, am leg not at QE'):
        Tg = with_gate(legs[mode], gname)
        ev = eval_rep([(st, eval_one(Tg, st, size, 'FLAT', 1000.0, 0)) for st in STARTS]); fu = fund_rep([(st, fund_one(Tg, st, size, 'FLAT', 0, 500.0)) for st in STARTS])
        print(f"  {gname:24s} EVAL  " + ' | '.join(f"{e}: pass {ev[e]['row'][30][0]:.0%}/{ev[e]['row'][60][0]:.0%}/{ev[e]['row'][90][0]:.0%} bust {ev[e]['row'][90][1]:.0%} running {ev[e]['row'][90][2]:.0%}" for e in EE if e in ev))
        print(f"  {'':24s} FUND  " + ' | '.join(f"{e}: alive {fu[e]['alive'][30]:.0%}/{fu[e]['alive'][60]:.0%}/{fu[e]['alive'][90]:.0%} paid {fu[e]['paid']:.0%} $180d {fu[e]['d180']:,.0f}" for e in EE if e in fu))
