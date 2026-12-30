"""4h vector rejection candidates with the 918-923 4h reads (young trend, YTD / month VWAP at the vector, low daily entropy, close near high). Usage: python3 -I scan4h.py <raw dir> <universe>"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
RAW, UNIV = sys.argv[1:3]; C = json.load(open('/home/claude/data918/out/cuts919.json')); AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
PRE = {0: .13, 1: .19, 2: .26, 3: .30}; FULL = {0: .12, 1: .16, 2: .24, 3: .26, 4: .41}
def load(f, daily=False):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close'])
def shan(x, nb=10):
    lo, hi = x.min(), x.max(); c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / len(x); c = c[c > 0]; return -(c * np.log(c)).sum() / np.log(nb)
rows = []
for s in [l.strip() for l in open(UNIV) if l.strip()]:
    try: D = load(f'{RAW}/{s}_1d.json', True); h = load(f'{RAW}/{s}_60m.json')
    except Exception: continue
    if len(D) < 260 or len(h) < 300: continue
    m = h.index.hour * 60 + h.index.minute; h = h[(m >= 570) & (m < 960)]; mm = h.index.hour * 60 + h.index.minute
    X = h.groupby(h.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    rg, lv, at, fl = run_state_machine(X); i = len(X) - 1
    if rg[i] != 1 or rg[i - 1] != 1: continue
    L, a = lv[i - 1], at[i - 1]; c, lo, hi = X.close.values[i], X.low.values[i], X.high.values[i]
    rej = lo <= L + .25 * a and c > L; dist = (c - L) / a
    if not rej and not (0 <= dist <= 1.0): continue
    _, _, atD, _ = run_state_machine(D); datr = atD[-1]; rgD, _, _, _ = run_state_machine(D)
    tp = (D.high + D.low + D.close) / 3
    def av(start):
        x = D.index >= start; return float((tp[x] * D.volume[x]).sum() / D.volume[x].sum())
    fb = [j for j, sg in fl if sg == 1 and j <= i]; age = i - fb[-1] if fb else 99
    ent = shan(np.log(D.close).diff().values[-40:]); ytd = abs(av(pd.Timestamp('2026-01-01')) - L) <= .5 * datr; mon = abs(av(pd.Timestamp('2026-12-01')) - L) <= .5 * datr
    clv = (c - lo) / (hi - lo) if hi > lo else np.nan
    pre = [('young trend', age <= C['4h_AGE'][0]), ('YTD VWAP at vector', ytd), ('month VWAP at vector', mon), ('low daily entropy', ent <= .807)]
    full = pre + ([('closed near 4h high', clv >= C['4h_CLV'][1])] if rej else [])
    n = sum(ok for _, ok in (full if rej else pre))
    rows.append(dict(tk=s, status='REJECTED last 4h bar' if rej else 'near, not yet', close=round(c, 2), vector_4h=round(L, 2), dist_atr=round(dist, 2), daily_vector='bull' if rgD[-1] == 1 else 'bear',
                     daily_entropy=round(ent, 3), met=', '.join(k for k, ok in (full if rej else pre) if ok), n=n, hist_win_2022=(FULL if rej else PRE)[min(n, 4 if rej else 3)]))
S = pd.DataFrame(rows).sort_values(['hist_win_2022', 'n'], ascending=False); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
print(S.to_string(index=False)); S.to_csv('/home/claude/data921/scan4h.csv', index=False)
