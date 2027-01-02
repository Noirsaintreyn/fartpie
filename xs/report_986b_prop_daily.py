"""Daily P&L of Rey's NQ prop stack (895 NOW set) in the friend's format + day-type / time-of-day profile for the pairing check."""
import pickle, numpy as np, pandas as pd
D = pickle.load(open('/home/claude/data833/prop_now_trades.pkl', 'rb')); rows = []
for (T_, u, yz), nm in zip(D['BASE_NEW'], D['NAMES']):
    if len(T_): rows.append(T_.assign(model=nm)[['day', 'm', 'pts', 'model'] + (['dir'] if 'dir' in T_ else [])])
for nm, T_ in D['NEWL'].items(): rows.append(T_.assign(model=nm)[['day', 'm', 'pts', 'model', 'dir']])
T = pd.concat(rows, ignore_index=True); T['day'] = pd.to_datetime(T.day).dt.normalize(); T = T[(T.day >= '2018-02-01') & (T.day <= '2026-01-30')]
Nq = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); Nq = Nq[Nq.rth].copy(); Nq['day'] = pd.to_datetime(Nq.day).dt.normalize(); Nq = Nq.sort_values('dt')
dd = Nq.groupby('day').agg(o=('open', 'first'), h=('high', 'max'), l=('low', 'min'), c=('close', 'last')); dd['rng'] = dd.h - dd.l
dd['adr'] = dd.rng.rolling(14).mean().shift(1); dd['cl'] = (dd.c - dd.l) / dd.rng; dd['body'] = (dd.c - dd.o).abs() / dd.rng
dd = dd.loc['2018-02-01':'2026-01-30']
P = T.groupby('day').agg(points=('pts', 'sum'), trades=('pts', 'size')).reindex(dd.index).fillna({'points': 0, 'trades': 0})
P['pct_adr'] = 100 * P.points / dd.adr
out = P[['points']].round(2).reset_index().rename(columns={'day': 'date'}); out['date'] = out.date.dt.strftime('%Y-%m-%d')
out.to_csv('/home/claude/data986b/rey_nq_daily_pnl.csv', index=False)
T.to_pickle('/home/claude/data986b/rey_nq_trades_private.pkl')
print(f"Rey NQ prop stack (895 NOW set: {', '.join(sorted(T.model.unique()))})")
print(f"  {len(T)} trades, {T.day.min():%Y-%m-%d} to {T.day.max():%Y-%m-%d}; trading days {int((P.trades > 0).sum())} of {len(P)} ({(P.trades > 0).mean():.0%}); avg {P.points.mean():+.2f} pts/day (1 contract per trade)")
print("  per model: " + ' | '.join(f"{m} n {len(g)} {g.pts.mean():+.1f}" for m, g in T.groupby('model')))
hasdir = T.dropna(subset=['dir']) if 'dir' in T else T.iloc[:0]
print(f"  long share (models that record direction): {(hasdir.dir > 0).mean():.0%} of {len(hasdir)}")
mm = T.m.astype(float); hh = (mm // 60).astype(int)
print("  entry time (ET): " + ' | '.join(f"{a}-{b}: {((mm >= a_) & (mm < b_)).mean():.0%}" for a, b, a_, b_ in (('overnight legs', '', -10, 0), ('<09:30', '09:30', 0, 570), ('09:30', '10:05', 570, 605), ('10:05', '12:00', 605, 720), ('12:00', '16:00', 720, 960), ('16:00+', '', 960, 2000))))
# day type, same idea as the friend's
near_open = dd.body <= .2; near_ext = ((dd.cl >= .8) | (dd.cl <= .2)) & ~near_open
print("\nDAY TYPE (NQ RTH): mean points/day and % of ADR")
for lab, msk in (('closes near its extreme (trend)', near_ext), ('closes near the open (chop)', near_open), ('other', ~near_ext & ~near_open)):
    g = P[msk]; print(f"  {lab:34s} days {msk.sum():4d}: {g.points.mean():+6.2f} pts/day, {g.pct_adr.mean():+.2f}% of ADR, win days {(g.points[g.trades > 0] > 0).mean():.0%}")
rq = pd.qcut(dd.rng / dd.adr, 3, labels=['low range', 'mid', 'high range'])
print("  by range vs ADR: " + ' | '.join(f"{k} {P[rq == k].points.mean():+.2f} pts ({P[rq == k].pct_adr.mean():+.2f}% ADR)" for k in ['low range', 'mid', 'high range']))
for per, msk in (('2018-21', dd.index.year <= 2021), ('2022+', dd.index.year >= 2022)):
    print(f"  {per}: trend {P[near_ext & msk].pct_adr.mean():+.2f}% ADR | chop {P[near_open & msk].pct_adr.mean():+.2f}% ADR")
print(f"\nsaved /home/claude/data986b/rey_nq_daily_pnl.csv ({len(out)} rows, columns date, points)")
