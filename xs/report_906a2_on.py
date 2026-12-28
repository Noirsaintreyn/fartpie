"""Report 906 T1 addendum: the overnight leg (OB 18:00-04:00, stop 0.35 x overnight range, every night; legs892 ON+ = positive-gamma nights at 0.4 units, ON- = negative at 0.1).
Correction before reading: the algo sizes POSITIVE-gamma nights 4x, so the declared direction for ON is pos > neg (906a printed neg - pos), and the 0DTE read for a night that starts at
18:00 must use OI known that evening (gex0p: report published the morning the night starts), not the next morning's report. Run: python3 -I xs/report_906a2_on.py"""
import pickle, numpy as np, pandas as pd
L = pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/legs892.pkl', 'rb'))
ON = pd.concat([L['ON+'].assign(leg='ON+'), L['ON-'].assign(leg='ON-')]); ON['day'] = pd.to_datetime(ON.day).dt.normalize(); ON = ON.sort_values('day').reset_index(drop=True)
Z = pd.read_csv('/home/claude/data906/feat0p/QQQ.csv', parse_dates=['date', 'nd']); B = Z.dropna(subset=['nd']).set_index('nd'); B.index = B.index.normalize()
G0p = B.gex0p.dropna(); GA = pd.read_csv('/home/claude/wt_main/live_data/gex/QQQ.csv', parse_dates=['date']).set_index('date').net_gex.sort_index(); GA.index = GA.index.normalize(); GA = GA.shift(1)
print('nights', len(ON), '| check: ON+ on all-expiry pos nights share', round((ON[ON.leg == 'ON+'].day.map(GA) >= 0).mean(), 3), '| 0DTE evening read on', int(ON.day.map(G0p).notna().sum()), 'nights')
X = ON[ON.day.map(G0p).notna() & ON.day.map(GA).notna()].copy(); X['mon'] = X.day.dt.to_period('M')
print('sign agreement 0DTE (evening OI) vs all-expiry on these nights:', round(((X.day.map(G0p) < 0) == (X.day.map(GA) < 0)).mean(), 3))
def era(d): y = d.year; return '18-19' if y <= 2019 else '20-21' if y <= 2021 else '22' if y == 2022 else '23-24' if y <= 2024 else '25-26'
def pt(a, b):
    d = (a.groupby('mon').pts.mean() - b.groupby('mon').pts.mean()).dropna(); return d.mean(), (d.mean() / (d.std() / np.sqrt(len(d))) if len(d) > 2 else np.nan)
for src, S_ in (('all-expiry', GA), ('0DTE evening', G0p)):
    pos = X.day.map(S_) >= 0; tr = X.day.dt.year.isin([2019, 2020, 2021]); e0 = X.day >= '2022-11-01'; h1 = e0 & (X.day < '2024-07-01'); h2 = X.day >= '2024-07-01'
    d, t = pt(X[pos], X[~pos]); a, _ = pt(X[pos & tr], X[~pos & tr]); b, _ = pt(X[pos & ~tr], X[~pos & ~tr]); c, tc = pt(X[pos & e0], X[~pos & e0]); c1, _ = pt(X[pos & h1], X[~pos & h1]); c2, _ = pt(X[pos & h2], X[~pos & h2])
    eras = ' '.join(f"{e} {X[pos & (X.day.map(era) == e)].pts.mean():+.1f}/{X[~pos & (X.day.map(era) == e)].pts.mean():+.1f}" for e in ['18-19', '20-21', '22', '23-24', '25-26'])
    ok = t >= 2 and np.sign(a) == np.sign(b) == 1
    print(f"  ON [{src:12s}] pos>neg  n {int(pos.sum())}/{int((~pos).sum())}  {X[pos].pts.mean():+.2f} vs {X[~pos].pts.mean():+.2f}  diff {d:+.2f} t {t:.2f} | train {a:+.2f} test {b:+.2f} | 0DTE-era {c:+.2f} t {tc:.2f} halves {c1:+.2f}/{c2:+.2f}{'  PASS' if ok else ''}")
    print(f"  {'':27s} eras pos/neg: {eras}")
    w = np.where(pos, .4, .1); print(f"  {'':27s} algo sizing (0.4 pos / 0.1 neg) total {np.sum(w * X.pts):+.1f} pts-units, daily-0DTE era {np.sum((w * X.pts)[e0.values]):+.1f}")
