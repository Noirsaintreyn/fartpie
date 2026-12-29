"""Scan: stocks near their daily / 4h vector with higher-timeframe confluence at the vector level. Usage: python3 -I scan918.py <raw dir> <universe file>"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
RAW, UNIV = sys.argv[1], sys.argv[2]; ETF = {'QQQ', 'SPY', 'IWM', 'SMH', 'GLD', 'SLV', 'TLT', 'MSTU'}
def load(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close'])
def four_h(h):
    m = h.index.hour * 60 + h.index.minute; h = h[(m >= 570) & (m < 960)].copy(); mm = h.index.hour * 60 + h.index.minute
    key = h.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')
    return h.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'))
def avwap(d, start):
    x = d[d.index >= start]
    if len(x) == 0: return np.nan
    tp = (x.high + x.low + x.close) / 3; return float((tp * x.volume).sum() / x.volume.sum()) if x.volume.sum() > 0 else np.nan
def pivots(d, L=5, look=250):
    x = d.iloc[-look:]; H, Lo = x.high.values, x.low.values; out = []
    for i in range(L, len(x) - L):
        if H[i] == H[i - L:i + L + 1].max(): out.append(('pivot high', H[i], x.index[i]))
        if Lo[i] == Lo[i - L:i + L + 1].min(): out.append(('pivot low', Lo[i], x.index[i]))
    return out
rows = []
for s in [l.strip() for l in open(UNIV) if l.strip()]:
    try: d = load(f'{RAW}/{s}_1d.json'); h = load(f'{RAW}/{s}_60m.json')
    except Exception as e: print('skip', s, e); continue
    if len(d) < 300: continue
    rg, lv, at, fl = run_state_machine(d); c = d.close.iloc[-1]; datr = at[-1]
    last_flip = d.index[fl[-1][0]] if fl else d.index[0]; prev_levels = pd.Series(lv).dropna().round(4).drop_duplicates().values[-12:-1]
    rv = np.log(d.close).diff().iloc[-20:].std() * np.sqrt(252)
    fri = d[d.index <= pd.Timestamp('2026-12-26')].close.iloc[-1]; mstart = d[d.index < pd.Timestamp('2026-12-01')].close.iloc[-1]
    REF = {'YTD VWAP': avwap(d, pd.Timestamp('2026-01-01')), 'Q4 VWAP': avwap(d, pd.Timestamp('2026-10-01')), 'Dec VWAP': avwap(d, pd.Timestamp('2026-12-01')),
           'VWAP from last daily flip': avwap(d, last_flip), 'VWAP from 52w high': avwap(d, d.high.iloc[-252:].idxmax()), 'VWAP from 52w low': avwap(d, d.low.iloc[-252:].idxmin()),
           'weekly 1-sigma low (RV)': fri * (1 - rv * np.sqrt(5 / 252)), 'weekly 1-sigma high (RV)': fri * (1 + rv * np.sqrt(5 / 252)),
           'monthly 1-sigma low (RV)': mstart * (1 - rv * np.sqrt(21 / 252)), 'monthly 1-sigma high (RV)': mstart * (1 + rv * np.sqrt(21 / 252))}
    PIV = pivots(d)
    tfs = [('D', d, rg, lv, at)]
    if len(h) > 200:
        f4 = four_h(h); r4, l4, a4, _ = run_state_machine(f4); tfs.append(('4h', f4, r4, l4, a4))
    for tf, x, R_, L_, A_ in tfs:
        reg, lev, a, cl, lo, hi = R_[-1], L_[-1], A_[-1], x.close.iloc[-1], x.low.iloc[-1], x.high.iloc[-1]
        if not np.isfinite(lev) or not np.isfinite(a): continue
        dist = (cl - lev) / a; near = (reg == 1 and 0 <= dist <= 1.0) or (reg == -1 and -1.0 <= dist <= 0)
        if not near: continue
        tol = 0.5 * datr if tf == 'D' else max(0.5 * a, 0.25 * datr); conf = [k for k, v in REF.items() if np.isfinite(v) and abs(v - lev) <= tol]
        conf += sorted({f"{k} {p:.2f} ({t:%b %d})" for k, p, t in PIV if abs(p - lev) <= tol})[:2]
        conf += [f"prior vector level {p:.2f}" for p in prev_levels if abs(p - lev) <= tol][:1]
        tested = (reg == 1 and lo <= lev + 0.25 * a and cl > lev) or (reg == -1 and hi >= lev - 0.25 * a and cl < lev)
        other = [t for t in tfs if t[0] != tf]; aligned = ''
        if other: aligned = 'bull' if other[0][2][-1] == 1 else 'bear'
        rows.append(dict(tk=s, etf=s in ETF, tf=tf, side='support (bull)' if reg == 1 else 'resistance (bear)', close=cl, level=lev, dist_atr=dist, tested=tested,
                         other_tf=aligned, n_conf=len(conf), conf='; '.join(conf), daily_atr_pct=datr / c))
S = pd.DataFrame(rows); S['score'] = S.n_conf + S.tested.astype(int) + ((S.side.str.startswith('support') & (S.other_tf == 'bull')) | (S.side.str.startswith('resist') & (S.other_tf == 'bear'))).astype(int)
S = S.sort_values(['score', 'n_conf'], ascending=False); S.to_csv('/home/claude/data918/scan918.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_colwidth', 140)
print(S[['tk', 'tf', 'side', 'close', 'level', 'dist_atr', 'tested', 'other_tf', 'score', 'conf']].round(2).to_string(index=False))
