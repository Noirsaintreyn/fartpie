"""891: do fixed contracts explain the yearly skew? volatility-adaptive size through the prop engine (IDEOLOGY 891)."""
import sys, copy, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import prop_eval_engine as PE
from prop_rules import RULEBOOK, STEP, V
P = pickle.load(open('/home/claude/data833/prop890_trades.pkl', 'rb')); days, trades, fomc = P['days'], P['trades'], P['fomc']
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['day'] = pd.to_datetime(n.day).dt.normalize()
d = n.groupby('day').agg(h=('high', 'max'), l=('low', 'min'), c=('close', 'last'), roll=('roll', 'max'))
tr_ = pd.concat([d.h - d.l, (d.h - d.c.shift()).abs(), (d.l - d.c.shift()).abs()], axis=1).max(axis=1).where(~d.roll); atr = tr_.rolling(14, min_periods=10).mean().shift(1)
ref = atr[(atr.index.year >= 2019) & (atr.index.year <= 2021)].median()
print(f"(a) NQ daily ATR(14), RTH, points - median by year (sizing reference = 2019-21 median {ref:.0f}):")
print('   ' + ' '.join(f"{y} {g.median():.0f}" for y, g in atr.groupby(atr.index.year) if y >= 2018))
rows = []
for k, dd in enumerate(days):
    a = atr.get(dd, np.nan)
    for t in trades[k]:
        t['micros'] = int(np.clip(round(5 * ref / a), 1, 20)) if a == a else 5; rows.append(dict(day=dd, pts=t['pts'], atr=a, mic=t['micros']))
T = pd.DataFrame(rows); T['yr'] = T.day.dt.year; T['u'] = T.pts / T.atr
g = T.groupby('yr').agg(n=('pts', 'size'), pts=('pts', 'mean'), u=('u', 'mean'), mic=('mic', 'median'))
print("   leg per trade by year: raw pts | ATR units | adaptive size (median MNQ)")
for y, r in g.iterrows(): print(f"   {y}: {int(r.n):3d} trades  {r.pts:+6.1f} pts  {r.u:+.3f} ATR  {r.mic:.0f} MNQ")
print(f"   spread of yearly means (2018-2025, std / |mean|): raw pts {g.loc[2018:2025, 'pts'].std() / abs(g.loc[2018:2025, 'pts'].mean()):.2f} | ATR units {g.loc[2018:2025, 'u'].std() / abs(g.loc[2018:2025, 'u'].mean()):.2f}")
# (b) engine with per-trade size
_orig = PE.run_step
def run_step_sized(step, trades_, days_, k0, micros, fomc_, max_cal_days=None):
    if micros != 'ADAPT': return _orig(step, trades_, days_, k0, micros, fomc_, max_cal_days)
    tt = [[dict(t, pts=t['pts'] * t['micros'] / 10, path=t['path'] * t['micros'] / 10, pts_fomc=None if t['pts_fomc'] is None else t['pts_fomc'] * t['micros'] / 10,
                path_fomc=None if t['path_fomc'] is None else t['path_fomc'] * t['micros'] / 10) for t in day] for day in trades_]
    return _orig(step, tt, days_, k0, 10, fomc_, max_cal_days)                 # scale each trade to its own size, run at 10 MNQ = $20 per scaled point
PE.run_step = run_step_sized
starts = [k for k in range(len(days)) if pd.Timestamp('2018-02-01') <= days[k] <= pd.Timestamp('2025-10-31')][::5]
LUCID = V(firm='LucidFlex', plan='Flex (reference)', eff_from='2018-01-01', steps=[STEP(dd='EOD_TRAIL_RT', lock=1e9, dll=1000.0, dll_mode='soft', consistency=.5, min_days=0)])
VERS = [LUCID, [v for v in RULEBOOK if v['plan'] == 'Combine 1-step, TopstepX (no DLL)'][0], [v for v in RULEBOOK if v['plan'] == 'Rapid'][0]]
print("\n(b) one eval bought, passed within 90 days, by start YEAR (fixed 5 MNQ vs adaptive size) | fail / running at 90 days overall")
for v in VERS:
    for mic, lab in ((5, 'fixed 5 MNQ'), ('ADAPT', 'adaptive')):
        R = []
        for k in starts:
            r = PE.run_eval(v, trades, days, k, mic, fomc, horizon_days=90, resets=True); R.append(dict(yr=days[k].year, s=PE.status_at(r, days, k, 90), res=r['outcome']))
        R = pd.DataFrame(R); py = R.groupby('yr').s.apply(lambda s: (s == 'pass').mean())
        tr = R[R.yr.between(2019, 2021)]; te = R[~R.yr.between(2019, 2021)]
        print(f"  {v['firm'] + ' ' + v['plan']:42s} {lab:12s} all {(R.s == 'pass').mean():4.0%} (fail {(R.s == 'fail').mean():.0%}, run {(R.s == 'running').mean():.0%}; with resets {(R.res == 'pass').mean():.0%}) | "
              f"train {(tr.s == 'pass').mean():.0%} test {(te.s == 'pass').mean():.0%} | by year " + ' '.join(f"{y} {p:.0%}" for y, p in py.items()) + f" | spread {py.std():.2f}")
