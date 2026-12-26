"""899: parity of the live engine (wt_main/prop_live.py) with research 894's flow-vector trades, and convergence of the live 1,500-bar vector window."""
import sys, os, pickle, numpy as np, pandas as pd
os.environ['PROP_DIR'] = '/tmp/proptest'; sys.path.insert(0, '/home/claude/wt_main'); import prop_live as PL
from vector_pine import run_state_machine
N = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); N = N[N.rth].copy(); N['dt'] = pd.to_datetime(N.dt); Nb = N.set_index('dt').sort_index()
g = Nb.groupby([Nb.index.normalize(), pd.Grouper(freq='15min', origin='start_day', offset='9h30min')])
q = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), roll=('roll', 'max')).dropna(subset=['close']); q.index = q.index.get_level_values(1)
q = q.reset_index().rename(columns={'dt': 't'}); q['t'] = pd.to_datetime(q.t)
reg, lv, _, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q)))); reg = np.asarray(reg)
E = pd.read_pickle('/home/claude/data883/events883.pkl'); E = E[(E.ld >= '2017-11-01') & (E.ld <= '2026-01-31')]
days = sorted(set(q.t.dt.date)); dset = pd.DatetimeIndex(days); f3 = set(d for lst in pd.Series(dset, index=dset).groupby(dset.to_period('M')).apply(lambda s: list(s.iloc[:3])) for d in lst)
LD = {r.ld.date(): r for r in E.itertuples()}
def info_of(d):
    inf = dict(ld=d in LD, tom=pd.Timestamp(d) in f3)
    if d in LD: r = LD[d]; inf.update(fix=r.fix.hour * 60 + r.fix.minute, pm_side=-int(np.sign(r.rel)), am_side=-int(np.sign(r.spym)))
    else: inf['fix'] = 660
    return inf
T = pd.DataFrame(PL.model_trades(q, reg, info_of)); T = T[T.i_exit.notna()]
rolli = set(np.where(q.roll.values)[0]); T = T[~T.i_entry.isin(rolli)]
T['pts'] = T.pts_gross - 1.0; T['day'] = pd.to_datetime(T.day); T = T[T.day >= '2018-02-01']
R = pickle.load(open('/home/claude/data833/r894.pkl', 'rb'))['LEGS3']
print('PARITY with research 894 (1 NQ, 1 pt cost):')
ok_all = True
for k in ('MEPM-V15', 'MEAM-V15', 'TOM-V15'):
    a = T[T.model == k].copy(); b = R[k].copy(); b['day'] = pd.to_datetime(b.day)
    ka = set(zip(a.day, (a.t_entry.dt.hour * 60 + a.t_entry.dt.minute), a.side)); kb = set(zip(b.day, b.m.astype(int), b['dir'].astype(int)))
    both = ka & kb; print(f'  {k:9s} live {len(a):3d} trades {a.pts.mean():+7.2f} pts | research {len(b):3d} {b.pts.mean():+7.2f} | same entries {len(both)} | only live {len(ka - kb)} | only research {len(kb - ka)}')
    ok_all &= (len(ka ^ kb) == 0) and abs(a.pts.sum() - b.pts.sum()) < 1e-6 * max(1, abs(b.pts.sum())) + 1e-6
print('  exact match:', ok_all)
print('\nWINDOW convergence (live uses the last 1,500 15m bars): state at the window end vs the full-history state')
rng = np.random.default_rng(899); pick = rng.choice(np.arange(3000, len(q)), 300, replace=False); mism = 0
for i in pick:
    w = q.iloc[i - 1499:i + 1]; r2, _, _, _ = run_state_machine(w[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(w)))); mism += int(np.asarray(r2)[-1] != reg[i])
print(f'  {len(pick)} random bars: {mism} mismatches ({mism / len(pick):.1%})')
print('\nCALENDAR checks:', PL.last_session_of_month(pd.Timestamp('2026-12-01').date()), PL.sessions(pd.Timestamp('2027-01-01').date(), pd.Timestamp('2027-01-10').date())[:3],
      PL.fix_minute(pd.Timestamp('2026-12-31').date()), PL.fix_minute(pd.Timestamp('2027-03-31').date()), PL.front_month(pd.Timestamp('2026-12-26').date()), PL.front_month(pd.Timestamp('2027-03-11').date()), PL.front_month(pd.Timestamp('2027-03-12').date()))
