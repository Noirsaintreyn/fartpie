"""865b: NQ futures 15m vector flips (both ways, flat by 16:00) by 200 MA state, in NQ points per contract (IDEOLOGY 865)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt); n['day'] = pd.to_datetime(n.day)
b = n.set_index('dt'); g = b.groupby([b.index.normalize(), pd.Grouper(freq='15min', origin='start_day', offset='9h30min')])
q = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), roll=('roll', 'max'), sym=('sym', 'last')).dropna(subset=['close']); q.index = q.index.get_level_values(1)
reg, lv, atr, _ = EM.run_state_machine(q[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(q)))); reg = np.asarray(reg)
c = q.close.values; sma = pd.Series(c).rolling(200).mean().values; day = q.index.normalize().values; last = np.r_[day[1:] != day[:-1], True]
dc = q.groupby(q.index.normalize()).close.last(); dsma = dc.rolling(200).mean(); dab = (dc > dsma).shift(1)      # daily 200 SMA state at the prior close
rows = []
for i in range(201, len(q)):
    s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
    if not s or last[i] or q.roll.iat[i]: continue
    j = i + 1
    while j < len(q) and reg[j] == reg[i] and not last[j] and day[j] == day[i]: j += 1
    if j >= len(q) or day[j] != day[i]: continue
    x = s * (c - sma)                                                                         # mirrored: > 0 = on the flip's side of the 200 MA
    if x[i] <= 0: st = 'AGAINST'
    else:
        cr = np.where((x[1:i + 1] > 0) & (x[:i] <= 0))[0]; k = cr[-1] + 1 if len(cr) else -999; st = 'DOUBLE' if i - k <= 2 else 'WITH'
    d = dab.get(pd.Timestamp(day[i])); dstate = None if d is None or d != d else ('daily with' if (d if s == 1 else not d) else 'daily against')
    rows.append(dict(t=q.index[i], side=s, st=st, dst=dstate, pts=s * (c[j] - c[i]) - .75, hour=q.index[i].hour + q.index[i].minute / 60))
T = pd.DataFrame(rows); T['yr'] = T.t.dt.year; T['era'] = np.select([T.yr <= 2017, T.yr <= 2019, T.yr == 2020, T.yr == 2021, T.yr == 2022, T.yr <= 2024], ['14-17', '18-19', '2020', '2021', '2022', '23-24'], '25-26')
T['split'] = np.where(T.yr.between(2019, 2021), 'train 19-21', 'test 18+22+')
days = T.t.dt.normalize().nunique()
for win, W in (('all RTH flips', T), ('NY AM flips (signal bar closing 09:45-11:30)', T[(T.hour >= 9.5) & (T.hour < 11.25)])):
    print(f"\n== NQ 15m vector flips, {win}: {len(W):,} trades, {len(W) / days:.2f} a day, all {W.pts.mean():+.2f} pts per contract")
    for col, order in (('st', ['AGAINST', 'DOUBLE', 'WITH']), ('dst', ['daily against', 'daily with'])):
        for s in order:
            g = W[W[col] == s]
            print(f"   {s:14s} {len(g) / len(W):4.0%} {g.pts.mean():+6.2f} pts | win {(g.pts > 0).mean():.0%} | " + ' '.join(f"{e} {x.pts.mean():+.1f}" for e, x in g.groupby('era')) + ' | ' + ' '.join(f"{k} {x.pts.mean():+.2f}" for k, x in g.groupby('split')))
    for side, lab in ((1, 'longs'), (-1, 'shorts')):
        g = W[W.side == side]; print(f"   {lab:6s}: " + ' | '.join(f"{s} {g[g.st == s].pts.mean():+.2f} (n {(g.st == s).sum()})" for s in ['AGAINST', 'DOUBLE', 'WITH']))
