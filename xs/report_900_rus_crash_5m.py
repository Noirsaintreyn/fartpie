"""900: Russell reconstitution and post -3% QQQ day paired with the NQ 5m vector (IDEOLOGY 900)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main/xs')
from vector_pine import run_state_machine
D = pd.read_pickle('/home/claude/data883/nq_daily887.pkl')
Y = pd.read_pickle('/home/claude/data883/yf883_daily.pkl'); q = Y['QQQ'].Close.copy(); q.index = pd.to_datetime(q.index).tz_localize(None).normalize(); qd = q.index
pos = pd.Series(np.arange(len(qd)), index=qd); r = q.pct_change()
CRASH = pd.DatetimeIndex([qd[pos[d] + 1] for d in r[r <= -.03].index if pos[d] + 1 < len(qd)])
RUS = pd.DatetimeIndex([qd[qd <= pd.date_range(f'{y}-06-01', f'{y}-06-30', freq='W-FRI')[-1]][-1] for y in range(2014, 2027)]); RUSN = pd.DatetimeIndex([qd[pos[d] + 1] for d in RUS if pos[d] + 1 < len(qd)])
lasth = np.sign(D.c - D.p1530)                      # each day's 15:30 -> 16:00 direction
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt); n = n.sort_values('dt').reset_index(drop=True)
reg = np.asarray(run_state_machine(n[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(n))))[0])
c = n.close.values; dv = n.dt.dt.normalize().values; last = np.r_[dv[1:] != dv[:-1], True]; rows = []
for i in range(201, len(n)):
    s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
    if not s or last[i] or n.roll.iat[i]: continue
    j = i + 1
    while j < len(n) and reg[j] == reg[i] and not last[j] and dv[j] == dv[i]: j += 1
    if j >= len(n) or dv[j] != dv[i]: continue
    e = n.dt.iat[i] + pd.Timedelta('5min'); rows.append(dict(day=pd.Timestamp(dv[i]), endm=e.hour * 60 + e.minute, side=s, pts=s * (c[j] - c[i]) - .75))
F = pd.DataFrame(rows); F = F[F.day >= '2014-01-01'].reset_index(drop=True); F['yr'] = F.day.dt.year
dpos = pd.Series(np.arange(len(D.index)), index=D.index); prevday = {d: D.index[dpos[d] - 1] for d in D.index[1:]}
F['prev_lh'] = [lasth.get(prevday.get(d), 0) for d in F.day]
def era(y): return '14-17' if y <= 2017 else '18-19' if y <= 2019 else '20-21' if y <= 2021 else '22-23' if y <= 2023 else '24-26'
def stat(lab, x):
    if not len(x): print(f'    {lab:34s} n 0'); return np.nan
    p = x.pts.values; tr = x.yr.between(2019, 2021); t = p.mean() / (p.std(ddof=1) / np.sqrt(len(p))) if len(p) > 1 else np.nan
    print(f"    {lab:34s} n {len(p):5d} mean {p.mean():+7.2f} median {np.median(p):+6.2f} t {t:5.2f} win {(p > 0).mean():.0%} | train {x[tr].pts.mean():+7.2f} (n {tr.sum()}) test {x[~tr].pts.mean():+7.2f} (n {(~tr).sum()}) | "
          + ' '.join(f"{e} {g.pts.mean():+.1f}({len(g)})" for e, g in x.groupby(x.yr.map(era))))
    return p.mean()
rusm = F.day.isin(RUSN) & (F.endm <= 630); crm = F.day.isin(CRASH) & (F.endm > 630)
print(f'NQ 5m flips 2014 - Jan 2026: {len(F)}; RUS events {F[F.day.isin(RUSN)].day.nunique()}, CRASH sessions {F[F.day.isin(CRASH)].day.nunique()}')
print('\nRUSSELL RECON, next morning flips by 10:30 (aligned = against the recon day last half hour):')
A = {}
A['rus_al'] = F[rusm & (F.side == -F.prev_lh) & (F.prev_lh != 0)]; A['rus_ag'] = F[rusm & (F.side == F.prev_lh)]
A['rus_oth'] = F[~F.day.isin(RUSN) & (F.endm <= 630) & (F.side == -F.prev_lh) & (F.prev_lh != 0)]
for k, lab in (('rus_al', 'aligned (fade)'), ('rus_ag', 'against'), ('rus_oth', 'other days, same fade side')): stat(lab, A[k])
print('\nAFTER A QQQ -3% DAY (post hoc event), flips after 10:30 (aligned = bull):')
A['cr_al'] = F[crm & (F.side == 1)]; A['cr_ag'] = F[crm & (F.side == -1)]; A['cr_oth'] = F[~F.day.isin(CRASH) & (F.endm > 630) & (F.side == 1)]
for k, lab in (('cr_al', 'aligned (bull)'), ('cr_ag', 'against (bear)'), ('cr_oth', 'other days, bull after 10:30')): stat(lab, A[k])
def passes(al, ag, oth):
    ok = True
    for half in (True, False):
        m = lambda x: x[x.yr.between(2019, 2021) == half].pts.mean()
        ok &= (m(al) > m(ag)) and (m(al) > m(oth))
    return ok
print(f"\nDECLARED RULE: RUS {'PASS' if passes(A['rus_al'], A['rus_ag'], A['rus_oth']) else 'FAIL'} | CRASH {'PASS' if passes(A['cr_al'], A['cr_ag'], A['cr_oth']) else 'FAIL'}")
print('\nSIZE GATES on the NQ 5m all-day book (aligned x1.5, against x0.5):')
def book(w):
    d = (F.pts * w).groupby(F.day).sum(); bd = pd.bdate_range(F.day.min(), F.day.max()); d = d.reindex(bd).fillna(0.0); cum = d.cumsum()
    return d.sum() / ((F.day.max() - F.day.min()).days / 365.25), d.mean() / d.std() * np.sqrt(252), (cum - cum.cummax()).min(), d
base = np.ones(len(F))
for lab, al, ag in (('base', None, None), ('RUS gate', A['rus_al'].index, A['rus_ag'].index), ('CRASH gate', A['cr_al'].index, A['cr_ag'].index)):
    w = base.copy()
    if al is not None: w[F.index.isin(al)] = 1.5; w[F.index.isin(ag)] = .5
    py, sh, dd, d = book(w); yr = d.groupby(d.index.year).sum()
    print(f"    {lab:10s} {py:+8.1f} pts/yr, Sharpe {sh:.3f}, max DD {dd:,.0f} pts | eras " + ' '.join(f"{e} {yr[[y for y in yr.index if era(y) == e]].sum():+,.0f}" for e in ('14-17', '18-19', '20-21', '22-23', '24-26')))
