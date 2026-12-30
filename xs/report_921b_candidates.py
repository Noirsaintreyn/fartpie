"""921 live step 1: candidates (bull daily vector, within 1 ATR above it, or rejected on the last bar). Usage: python3 -I cands921.py <raw dir> <universe> <out csv>"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
RAW, UNIV, OUT = sys.argv[1:4]
def load(f):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    return pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t).dropna(subset=['close'])
rows = []
for s in [l.strip() for l in open(UNIV) if l.strip()]:
    try: D = load(f'{RAW}/{s}_1d.json')
    except Exception: continue
    if len(D) < 300: continue
    rg, lv, at, fl = run_state_machine(D); i = len(D) - 1
    if rg[i] != 1 or rg[i - 1] != 1: continue
    L, a = lv[i - 1], at[i - 1]; c, lo, hi, o, v = (D[k].values[i] for k in ('close', 'low', 'high', 'open', 'volume'))
    rej = lo <= L + .25 * a and c > L; dist = (c - L) / a
    if not rej and not (0 <= dist <= 1.0): continue
    fb = [j for j, sg in fl if sg == 1 and j <= i]; lf = fb[-1]
    hi_i = lf + int(np.argmax(D.high.values[lf:i])) if lf < i else lf
    piv = [D.low.values[k] for k in range(5, len(D) - 5) if D.low.values[k] == D.low.values[k - 5:k + 6].min() and D.index[i] - pd.Timedelta(days=365) <= D.index[k] <= D.index[i] - pd.Timedelta(days=7)]
    s50 = D.close.rolling(50).mean().values[i - 1]; rv = np.log(D.close).diff().iloc[-21:-1].std() * np.sqrt(252)
    rows.append(dict(tk=s, status='REJECTED TODAY' if rej else 'near, not yet', close=c, vector=L, dist_atr=dist, atr=a, PIVOT=float(any(abs(p - L) <= .5 * a for p in piv)),
                     EXT=(D.high.values[lf:i].max() - L) / a if lf < i else 0.0, PBARS=i - hi_i, SMA50AT=float(abs(s50 - L) <= .5 * a), CLV=(c - lo) / (hi - lo) if hi > lo else np.nan,
                     RVOL=v / D.volume.values[i - 20:i].mean(), rv20=rv, flip_date=D.index[lf].date()))
pd.DataFrame(rows).to_csv(OUT, index=False); print(len(rows), 'candidates')
