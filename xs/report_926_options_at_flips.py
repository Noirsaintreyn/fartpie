"""926 (declared in IDEOLOGY before results): options-market state around Nasdaq-100 weekly bear flips, flushes vs fakes, the 2022 path, and NOW.
Usage: python3 -I report_926_options_at_flips.py <data924 raw> <data926 raw> <skew872.pkl> <gex QQQ.csv>"""
import json, sys, itertools, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs'); from vector_pine import run_state_machine
R1, R2, SKP, GXP = sys.argv[1:5]
def ld(path, full=False):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close']); d = d[~d.index.duplicated()]
    return d if full else d.close
NDXd = ld(f'{R1}/NDX_1d.json', True); NDXd['volume'] = NDXd.volume.fillna(0)
W = NDXd.resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna(subset=['close'])
rg, lv, at, fl = run_state_machine(W); BEAR = [W.index[i] for i, s in fl if s == -1]
LAB = {'1990-08-24': 'fake', '2000-11-10': 'FLUSH', '2004-08-06': 'fake', '2006-05-19': 'fake', '2008-02-29': 'fake', '2008-09-26': 'FLUSH', '2011-08-19': 'fake',
       '2020-03-20': 'fake', '2022-02-18': 'FLUSH', '2026-03-27': 'fake', '2026-11-20': 'NOW'}
LAB = {pd.Timestamp(k): v for k, v in LAB.items()}
print('NDX weekly bear flips found:', [d.date().isoformat() for d in BEAR if d.year >= 1990]); print('labelled:', {k.date().isoformat(): v for k, v in LAB.items()}, '\n')
V, V3, VV, VXN, SK, SPX, NDX = ld(f'{R1}/VIX_1d.json'), ld(f'{R1}/VIX3M_1d.json'), ld(f'{R1}/VVIX_1d.json'), ld(f'{R2}/VXN_1d.json'), ld(f'{R2}/SKEW_1d.json'), ld(f'{R1}/GSPC_1d.json'), NDXd.close
rv = lambda s: np.log(s).diff().rolling(20).std() * np.sqrt(252) * 100
pct = lambda s: s.rolling(252, min_periods=200).apply(lambda w: (w <= w[-1]).mean(), raw=True)
pc = pd.read_csv(f'{R2}/equitypc.csv', skiprows=2); pc.columns = [c.strip() for c in pc.columns]; pc.index = pd.to_datetime(pc.DATE.astype(str).str.strip(), format='mixed'); EPC = pd.to_numeric(pc['P/C Ratio'], errors='coerce').rolling(20).mean()
S = pd.read_pickle(SKP); q = S[S.tk == 'QQQ'].set_index('day').sort_index(); q.index = pd.to_datetime(q.index)
G = pd.read_csv(GXP, parse_dates=['date']).set_index('date').sort_index()
QATM = q.ATM * 100; QRR = q.RR25 * 100; QRRz = (q.RR25 - q.RR25.rolling(252, min_periods=200).mean()) / q.RR25.rolling(252, min_periods=200).std()
QPC = G.put_vol.rolling(20).sum() / G.call_vol.rolling(20).sum(); QPCp = pct(QPC); GEX = G.net_gex / 1e9; GEXp = pct(G.net_gex); QVRP = QATM - rv(G.spot).reindex(QATM.index)
READS = {  # name: (series, decimals)
 'VIX': (V, 1), 'VIX 1y pct': (pct(V) * 100, 0), 'VIX/VIX3M': (V / V3, 3), 'VVIX': (VV, 0), 'VRP S&P (VIX - realized)': (V - rv(SPX), 1),
 'VXN': (VXN, 1), 'VXN - VIX': (VXN - V, 1), 'VRP NDX (VXN - realized)': (VXN - rv(NDX), 1), 'SKEW index': (SK, 1), 'SKEW 1y pct': (pct(SK) * 100, 0),
 'Cboe equity P/C 20d': (EPC, 2), 'QQQ ATM IV': (QATM, 1), 'QQQ 25d skew (call-put IV)': (QRR, 1), 'QQQ skew z 1y': (QRRz, 2), 'QQQ put/call vol 20d': (QPC, 2),
 'QQQ P/C 1y pct': (QPCp * 100, 0), 'QQQ net GEX ($bn)': (GEX, 2), 'QQQ GEX 1y pct': (GEXp * 100, 0), 'QQQ VRP (ATM - realized)': (QVRP, 1)}
def at_(s, d, lag=0):
    s = s.dropna(); s = s[s.index <= d]
    if not len(s) or (d - s.index[-1]).days > 7: return np.nan
    i = len(s) - 1 - lag; return s.iloc[i] if i >= 0 else np.nan
def fwd(s, d, k):
    s = s.dropna(); j = s.index.searchsorted(d, side='right') - 1
    return s.iloc[j + k] if j >= 0 and j + k < len(s) and (d - s.index[j]).days <= 7 else np.nan
flips = list(LAB)
rows = {}
for nm, (s, dp) in READS.items():
    rows[nm] = {d: at_(s, d) for d in flips}; rows[nm + '  (8w chg)'] = {d: at_(s, d) - at_(s, d, 40) for d in flips}
T = pd.DataFrame(rows).T; T.columns = [f"{d:%Y-%m} {LAB[d][:5]}" for d in flips]
def sep(r):
    fl = [r.iloc[i] for i, d in enumerate(flips) if LAB[d] == 'FLUSH' and np.isfinite(r.iloc[i])]; fk = [r.iloc[i] for i, d in enumerate(flips) if LAB[d] == 'fake' and np.isfinite(r.iloc[i])]
    if len(fl) < 2 or len(fk) < 2: return f'n {len(fl)}v{len(fk)}: too few'
    chance = 1 / len(list(itertools.combinations(range(len(fl) + len(fk)), len(fl)))) * 2
    if min(fl) > max(fk): return f'{len(fl)}v{len(fk)} SEPARATES (flushes higher; chance {chance:.0%})'
    if max(fl) < min(fk): return f'{len(fl)}v{len(fk)} SEPARATES (flushes lower; chance {chance:.0%})'
    return f'{len(fl)}v{len(fk)} overlap'
T['flush vs fake'] = T.apply(sep, axis=1)
pd.set_option('display.width', 400); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 60)
print('AT THE FLIP WEEK (Friday close) and change over the prior 8 weeks:'); print(T.round(2).to_string())
print('\nAFTER THE FLIP: +25 trading days (time elapsed since the Nov 20 2026 flip)')
AFT = {}
for nm, s in (('VIX', V), ('VXN', VXN), ('SKEW index', SK), ('VIX/VIX3M', V / V3), ('VVIX', VV)):
    AFT[nm + ' at +25d'] = {d: fwd(s, d, 25) for d in flips}; AFT[nm + ' chg flip->+25d'] = {d: fwd(s, d, 25) - at_(s, d) for d in flips}
AFT['NDX % vs flip close at +25d'] = {d: (fwd(NDX, d, 25) / at_(NDX, d) - 1) * 100 for d in flips}
AFT['NDX % max drawdown to +25d'] = {d: (NDX[(NDX.index > d)].iloc[:25].min() / at_(NDX, d) - 1) * 100 if (NDX.index > d).sum() else np.nan for d in flips}
A = pd.DataFrame(AFT).T; A.columns = T.columns[:-1]; A['flush vs fake'] = A.apply(sep, axis=1); print(A.round(2).to_string())
print('\nTHE 2022 PATH (month-end):')
me = pd.date_range('2021-10-31', '2022-12-31', freq='ME'); P = {}
for d in me:
    P[d.strftime('%Y-%m')] = {'QQQ': at_(G.spot, d), 'NDX vs wk vector': '', 'QQQ ATM IV': at_(QATM, d), 'QQQ skew': at_(QRR, d), 'QQQ P/C 20d': at_(QPC, d), 'QQQ GEX $bn': at_(GEX, d),
                              'QQQ VRP': at_(QVRP, d), 'VIX': at_(V, d), 'VXN': at_(VXN, d), 'VIX/VIX3M': at_(V / V3, d), 'VVIX': at_(VV, d), 'SKEW': at_(SK, d)}
    w = W.index[W.index <= d][-1]; i = W.index.get_loc(w); P[d.strftime('%Y-%m')]['NDX vs wk vector'] = 'bull' if rg[i] == 1 else 'BEAR'
print(pd.DataFrame(P).T.to_string(float_format=lambda x: f'{x:.2f}'))
print('\n2022 extremes: max VIX %.1f (%s), max VXN %.1f, days VIX/VIX3M > 1: %d of %d, QQQ GEX negative on %d%% of 2022 days, QQQ skew 2022 median %.1f vs 2018-21 median %.1f' % (
    V['2022'].max(), V['2022'].idxmax().date(), VXN['2022'].max(), ((V / V3)['2022'] > 1).sum(), ((V / V3)['2022']).count(), (GEX['2022'] < 0).mean() * 100, QRR['2022'].median(), QRR['2018':'2021'].median()))
for y in ('2008', '2020', '2026'):
    print(f'  {y}: max VIX {V[y].max():.1f}, days VIX/VIX3M > 1: {((V / V3)[y] > 1).sum()} of {((V / V3)[y]).count()}' + (f', QQQ GEX negative {(GEX[y] < 0).mean() * 100:.0f}% of days' if y != '2008' else ''))
print('\nNOW:'); d = pd.Timestamp('2026-12-29')
for nm, (s, dp) in READS.items():
    s2 = s.dropna(); last = s2.index[-1]; print(f"  {nm:28s} {s2.iloc[-1]:8.{dp}f}  (as of {last.date()})")
