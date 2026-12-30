import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def load(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close']); d['volume'] = d.volume.fillna(0)
    return d[~d.index.duplicated()]
def weekly(f):
    W = load(f).resample('W-FRI').agg(AGG).dropna(subset=['close']); rg, lv, at, fl = run_state_machine(W)
    return W, pd.Series(rg, index=W.index), pd.Series(lv, index=W.index), [W.index[i] for i, s in fl if s == 1], [W.index[i] for i, s in fl if s == -1]
N, NR, NL, _, NB = weekly('raw/NDX_1d.json')
AS = {'5y yield': 'FVX', '10y yield': 'TNX', 'gold': 'GCF', 'crude': 'CLF', 'dollar': 'DX-Y_NYB', 'S&P 500': 'GSPC', 'semis (SOX)': 'SOX', 'credit (HYG/IEF)': None}
WK = {k: weekly(f'raw/{v}_1d.json') for k, v in AS.items() if v}
H = load('raw/HYG_1d.json').close; I = load('raw/IEF_1d.json').close; HI = (H / I).dropna(); hi = pd.DataFrame({'open': HI, 'high': HI, 'low': HI, 'close': HI, 'volume': 0}).resample('W-FRI').agg(AGG).dropna(subset=['close'])
r_, l_, a_, f_ = run_state_machine(hi); WK['credit (HYG/IEF)'] = (hi, pd.Series(r_, index=hi.index), pd.Series(l_, index=hi.index), [hi.index[i] for i, s in f_ if s == 1], [hi.index[i] for i, s in f_ if s == -1])
IRX = load('raw/IRX_1d.json').close; TNX = load('raw/TNX_1d.json').close; FVX = load('raw/FVX_1d.json').close; VIX = load('raw/VIX_1d.json').close
OUT = {pd.Timestamp('1987-10-23'): 'fake', pd.Timestamp('1988-07-29'): 'fake', pd.Timestamp('1990-08-24'): 'fake', pd.Timestamp('2000-11-10'): 'FLUSH', pd.Timestamp('2004-08-06'): 'fake',
       pd.Timestamp('2006-05-19'): 'fake', pd.Timestamp('2008-02-29'): 'fake*', pd.Timestamp('2008-09-26'): 'FLUSH', pd.Timestamp('2011-08-19'): 'fake', pd.Timestamp('2020-03-20'): 'fake',
       pd.Timestamp('2022-02-18'): 'FLUSH', pd.Timestamp('2026-03-27'): 'fake', pd.Timestamp('2026-11-20'): 'NOW'}
def state(name, d):
    W, R, L, ups, dns = WK[name]; R = R[R.index <= d]
    if not len(R) or (d - R.index[-1]).days > 10: return '   n/a  '
    rec = [u for u in ups if d - pd.Timedelta(weeks=8) <= u <= d]; rcd = [x for x in dns if d - pd.Timedelta(weeks=8) <= x <= d]
    tag = ' (new)' if (rec and R.iloc[-1] == 1) or (rcd and R.iloc[-1] == -1) else ''
    return ('BULL' if R.iloc[-1] == 1 else 'bear') + tag
def chg(s, d, w=26):
    a = s[s.index <= d]; b = s[s.index <= d - pd.Timedelta(weeks=w)]
    return (a.iloc[-1] - b.iloc[-1]) if len(a) and len(b) else np.nan
rows = []
for d, o in OUT.items():
    r = dict(flip=d.date(), outcome=o)
    for k in WK: r[k] = state(k, d)
    r['3m bill 26w chg'] = chg(IRX, d); r['5y 26w chg'] = chg(FVX, d); r['curve 10y-3m'] = (TNX[TNX.index <= d].iloc[-1] - IRX[IRX.index <= d].iloc[-1]); v = VIX[VIX.index <= d]; r['VIX'] = v.iloc[-1] if len(v) and d.year >= 1990 else np.nan
    rows.append(r)
T = pd.DataFrame(rows); pd.set_option('display.width', 320); pd.set_option('display.max_columns', 30)
print(T.round(2).to_string(index=False))
print("\nNOW (Dec 29 2026):", {k: state(k, pd.Timestamp('2026-12-29')) for k in WK})
for k in ('5y yield', '10y yield', 'gold', 'crude', 'dollar', 'credit (HYG/IEF)'):
    W, R, L, ups, dns = WK[k]; print(f"  {k}: close {W.close.iloc[-1]:.3f} vector {L.iloc[-1]:.3f} last bull flip {ups[-1].date() if ups else '-'} last bear flip {dns[-1].date() if dns else '-'}")
print(f"  3m bill {IRX.iloc[-1]:.2f} (26w chg {chg(IRX, IRX.index[-1]):+.2f}), 5y {FVX.iloc[-1]:.2f} (26w chg {chg(FVX, FVX.index[-1]):+.2f}), curve 10y-3m {TNX.iloc[-1] - IRX.iloc[-1]:+.2f}, VIX {VIX.iloc[-1]:.1f}")
