"""Nov 30 2026 (Rey: 'maybe time of flips: start of day/week/month/quarter/year, or certain times between'): calendar and time-of-day timing of vector flips.
Tags (declared before running): first / last session of week, month, quarter, year; Monday; Friday; turn-of-month (last 2 + first 3 sessions); NQ time-of-day blocks of the 15m flip bar (ET): overnight 18-3, London 3-8, pre-open 8-9:30, open 9:30-10:30, midday 10:30-14, PM 14-15:30, close 15:30-17.
Books: NQ 15m flips (pts), large-cap daily flips (b302 ret), small sub-$5 daily flips (flip_history r winsorized). ON-minus-OFF, date-clustered OLS (cell from 561). Trials: 15 day tags x 3 books + 7 time blocks = 52; Bonferroni alpha ~.001 -> admit only |t|>=3.3 in test AND same sign train AND same sign in 2022-23 and 2024-26."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'xs'); import report_561_anchored_vwap_flips as R; import report_562_all_bands as R2
W = pickle.load(open(R.S + 'ext/wide_daily_ohlcv.pkl', 'rb'))
cal = pd.DatetimeIndex(sorted(set().union(*[set(q.index) for q in list(W.values())[:300]]))); cal = cal[cal >= '2017-06-01']
cs = pd.Series(cal, index=cal); k = lambda f: cs.groupby(f(cs)).transform
wk = cs.dt.isocalendar().week.astype(int) + 100 * cs.dt.isocalendar().year.astype(int); mo = cs.dt.year * 100 + cs.dt.month; qt = cs.dt.year * 10 + cs.dt.quarter; yr = cs.dt.year
T = pd.DataFrame(index=cal)
for nm, g in (('week', wk), ('month', mo), ('quarter', qt), ('year', yr)):
    T[f'first_{nm}'] = cs.groupby(g).transform('min') == cs; T[f'last_{nm}'] = cs.groupby(g).transform('max') == cs
T['mon'] = cal.dayofweek == 0; T['fri'] = cal.dayofweek == 4
rk = cs.groupby(mo).cumcount(); rn = cs.groupby(mo).cumcount(ascending=False); T['tom'] = (rn <= 1) | (rk <= 2)
DAY = ['first_week', 'last_week', 'first_month', 'last_month', 'first_quarter', 'last_quarter', 'first_year', 'last_year', 'mon', 'fri', 'tom']
def addcal(D, dcol):
    d = pd.to_datetime(D[dcol]).dt.normalize(); t = T.reindex(d.values); t.index = D.index
    for c in DAY: D[c] = t[c].fillna(False).astype(bool)
    return D
def table(name, D, y, extra=()):
    print(f'\n===== {name} (outcome {y}); n {len(D)}'); out = []
    for c in list(DAY) + list(extra):
        m = D[c].astype(bool); res = R.cell(D, m, y); s = f'  {c:<14}'
        for kk, v in res.items(): s += f'| {kk[:7]:<7} ' + ('  n/a        ' if v is None else f'n{v[0]:5d} d{v[3]:+8.3f} t{v[4]:+5.1f} ') + ' '
        print(s); out.append((name, c, res))
    return out
ALL = []
N = R2.nq(); N['dt'] = N.t; h = N.t.dt.hour + N.t.dt.minute / 60
for nm, lo, hi in (('tb_overnight', 18, 27), ('tb_london', 3, 8), ('tb_preopen', 8, 9.5), ('tb_open', 9.5, 10.5), ('tb_midday', 10.5, 14), ('tb_pm', 14, 15.5), ('tb_close', 15.5, 17)):
    N[nm] = ((h >= lo) & (h < hi)) | ((h + 24 >= lo) & (h + 24 < hi) if hi > 24 else False)
N = addcal(N, 't'); ALL += table('NQ 15m flips', N, 'pts', [c for c in N.columns if c.startswith('tb_')])
B = pd.read_parquet(R.S + 'b302.parquet'); B['entry'] = pd.to_datetime(B.entry); B['d'] = B.entry.dt.normalize(); B = B[['tk', 'd', 'ret']].reset_index(drop=True)
B['day'] = B.d; B['era'] = R.eraof(B.d); B['elig'] = True; B = addcal(B, 'd'); ALL += table('LARGE-cap flips', B, 'ret')
F = pd.read_csv('flip_history.csv', parse_dates=['d']); F['rw'] = F.r.clip(F.r.quantile(.05), F.r.quantile(.95)); F['day'] = F.d; F['era'] = R.eraof(F.d); F['elig'] = True; F = addcal(F, 'd'); ALL += table('SMALL sub-$5 flips', F, 'rw')
print('\n===== SCAN ranked by |t| in test')
rows = []
for nm, c, res in ALL:
    te, tr, a, b = res.get('test'), res.get('train 2019-21'), res.get('2022-23'), res.get('2024-26')
    if te is None: continue
    sg = lambda v: None if v is None else np.sign(v[3])
    rows.append((abs(te[4]), nm, c, te[0], te[3], te[4], None if tr is None else tr[4], None if a is None else a[4], None if b is None else b[4], 'ADMIT' if abs(te[4]) >= 3.3 and tr and sg(tr) == sg(te) and a and sg(a) == sg(te) and b and sg(b) == sg(te) else ''))
rows.sort(key=lambda x: -x[0])
for r in rows[:20]: print(f'  {r[1]:<20} {r[2]:<14} n_test {r[3]:5d} d {r[4]:+.3f} t_test {r[5]:+.1f} | train t {r[6]} | 22-23 t {r[7]} | 24-26 t {r[8]} {r[9]}')
print(f'  cells {len(rows)}; |t|>=2: {sum(1 for r in rows if r[0] >= 2)} (chance ~{0.05 * len(rows):.0f}); |t|>=3.3: {sum(1 for r in rows if r[0] >= 3.3)}; admitted {sum(1 for r in rows if r[9])}')
