"""958 scan (not a test): weekly and monthly vector flips into 2027, Yahoo weekly (10y) / monthly (max) / daily (2y) through the Dec 31 2026 close.
Base rates (descriptive): every weekly / monthly bull flip in the same history, held to the vector exit. Run: python -I xs/scan958_weekly_monthly.py (reads /home/claude/data958/raw)."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
RAW = '/home/claude/data958/raw/'; NAMES = open('/home/claude/data958/names.txt').read().split()
ETF = {'GLD', 'IWM', 'QQQ', 'SLV', 'SMH', 'SOXX', 'TLT', 'XLK', 'SPY'}
def bars(tk, iv):
    r = json.load(open(f'{RAW}{tk}_{iv}.json'))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t); d['volume'] = d.volume.fillna(0)
    if iv in ('1wk', '1mo') and len(d) >= 2:
        # Yahoo appends a live row dated today inside the current week / month: merge it into that bar
        a, b = d.index[-2], d.index[-1]; same = (b - a).days < 7 if iv == '1wk' else (a.year, a.month) == (b.year, b.month)
        if same and np.isfinite(d.close.iat[-1]):
            d.iloc[-2, d.columns.get_loc('high')] = np.nanmax([d.high.iat[-2], d.high.iat[-1]]); d.iloc[-2, d.columns.get_loc('low')] = np.nanmin([d.low.iat[-2], d.low.iat[-1]])
            d.iloc[-2, d.columns.get_loc('close')] = d.close.iat[-1]; d = d.iloc[:-1]
    d = d.dropna(subset=['open', 'high', 'low', 'close']); return d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]
def vec(d):
    rg, lv, at, fl = run_state_machine(d[['open', 'high', 'low', 'close', 'volume']]); return np.asarray(rg, float), np.asarray(lv, float), np.asarray(at, float), [(i, s) for i, s in fl]
rows = []; hist = []
for tk in NAMES:
    try: W = bars(tk, '1wk'); Mo = bars(tk, '1mo'); D = bars(tk, '1d')
    except Exception: continue
    if len(W) < 60: continue
    lp = np.log(D.close); mom = (lp.shift(21) - lp.shift(252)).iloc[-1] if len(D) > 260 else np.nan
    px = W.close.iat[-1]; out = dict(tk=tk, etf=tk in ETF, close=px, mom12=mom, d_reg=vec(D)[0][-1] if len(D) > 60 else np.nan)
    for lab, X, recent in (('W', W, 9), ('M', Mo, 3)):
        if len(X) < 40: continue
        rg, lv, at, fl = vec(X); n = len(X)
        out[f'{lab}_reg'] = rg[-1]; out[f'{lab}_line'] = lv[-1] - rg[-1] * .35 * at[-1]; out[f'{lab}_risk%'] = rg[-1] * (px - out[f'{lab}_line']) / px
        last = [(i, s) for i, s in fl if i >= n - recent]
        out[f'{lab}_flip'] = (X.index[last[-1][0]].strftime('%Y-%m-%d'), int(last[-1][1])) if last else None
        # history: every bull / bear flip held to the next flip (or still open at the last close)
        for k, (i, s) in enumerate(fl):
            j = fl[k + 1][0] if k + 1 < len(fl) else n - 1
            hist.append(dict(tk=tk, tf=lab, side=s, t=X.index[i], ret=s * (X.close.iat[j] / X.close.iat[i] - 1), hold=j - i, open=k + 1 >= len(fl),
                             mom=np.nan))
    rows.append(out)
O = pd.DataFrame(rows); H = pd.DataFrame(hist)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 200)
print(f"958 SCAN: {len(O)} names, Yahoo bars through the Dec 31 2026 close (the current week runs to Jan 2; December's monthly bar is complete).")
print('\nBASE RATES (descriptive, all names, every flip in the fetched history held to the next flip of the same vector; still-open trades marked at the last close):')
for tf, lab in (('W', 'weekly'), ('M', 'monthly')):
    for sd in (1, -1):
        g = H[(H.tf == tf) & (H.side == sd) & (H.t >= '2012-01-01')]
        if len(g) < 30: continue
        unit = 'weeks' if tf == 'W' else 'months'
        print(f"  {lab:7s} {'bull' if sd == 1 else 'bear'} flips since 2012: n {len(g):5d} | win {(g.ret > 0).mean():.0%} | median {g.ret.median():+.1%} mean {g.ret.mean():+.1%} | median hold {g.hold.median():.0f} {unit} | "
              f"best 10% {g.ret.quantile(.9):+.0%} worst 10% {g.ret.quantile(.1):+.0%} | by year of flip (median): " + ' '.join(f"{y % 100:02d} {q.ret.median():+.0%}" for y, q in g.groupby(g.t.dt.year) if y >= 2018 and len(q) >= 10))
def flipdate(v): return v[0] if isinstance(v, tuple) else ''
def flipside(v): return v[1] if isinstance(v, tuple) else 0
for c in ('W_flip', 'M_flip'): O[c + '_date'] = O[c].map(flipdate); O[c + '_side'] = O[c].map(flipside)
cols = ['tk', 'close', 'mom12', 'd_reg', 'W_reg', 'W_flip_date', 'W_line', 'W_risk%', 'M_reg', 'M_flip_date', 'M_line', 'M_risk%']
fmt = lambda df: df[cols].to_string(index=False, float_format=lambda x: f'{x:.2f}', formatters={'mom12': lambda x: f'{x:+.0%}' if np.isfinite(x) else 'nan', 'W_risk%': lambda x: f'{x:.1%}', 'M_risk%': lambda x: f'{x:.1%}'})
print('\nMONTHLY BULL FLIPS in Oct-Dec 2026 (line = the close that would flip it back; risk% = distance from the Dec 31 close):')
print(fmt(O[(O.M_flip_side == 1)].sort_values('M_flip_date', ascending=False)))
print('\nWEEKLY BULL FLIPS since early Nov 2026 (the last 9 weekly bars, the current week included as of Dec 31):')
print(fmt(O[(O.W_flip_side == 1)].sort_values('W_flip_date', ascending=False)))
print('\nMONTHLY BEAR FLIPS in Oct-Dec 2026:'); print(fmt(O[(O.M_flip_side == -1)].sort_values('M_flip_date', ascending=False)))
print('\nWEEKLY BEAR FLIPS since early Nov 2026:'); print(fmt(O[(O.W_flip_side == -1)].sort_values('W_flip_date', ascending=False)))
print('\nBOTH weekly AND monthly bull right now, 12-1 momentum > 0 (the trend-following set; risk to the weekly line):')
print(fmt(O[(O.W_reg == 1) & (O.M_reg == 1) & (O.mom12 > 0)].sort_values('W_risk%')))
O.to_csv('/home/claude/data958/scan958.csv', index=False); H.to_pickle('/home/claude/data958/hist958.pkl')
