"""919 list: today's daily / 4h vector rejections and near-vector names scored on the 918/919 category. Usage: python3 -I list919.py <raw dir> <universe> <cuts json> <out csv>"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, '/home/claude/fartpie/xs')
from vector_pine import run_state_machine
RAW, UNIV, CUTS, OUT = sys.argv[1:5]; C = json.load(open(CUTS)); AGG = {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}
def load(f, daily=False):
    r = json.load(open(f))['chart']['result'][0]; q = r['indicators']['quote'][0]
    t = pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=t.normalize() if daily else t).dropna(subset=['close']); return d
Q = load(f'{RAW}/QQQ_1d.json', True); qr, _, _, _ = run_state_machine(Q); QBEAR = qr[-1] == -1
rows = []
for s in [l.strip() for l in open(UNIV) if l.strip()]:
    try: D = load(f'{RAW}/{s}_1d.json', True); h = load(f'{RAW}/{s}_60m.json')
    except Exception: continue
    if len(D) < 300: continue
    m = h.index.hour * 60 + h.index.minute; h = h[(m >= 570) & (m < 960)]; mm = h.index.hour * 60 + h.index.minute
    H4 = h.groupby(h.index.normalize() + pd.to_timedelta(np.where(mm < 810, 570, 810), unit='m')).agg(AGG)
    rgD, lvD, atD, flD = run_state_machine(D); d0 = D.index[-1]; dprev = D.index[-2]; datr = atD[-2]
    tp = (D.high + D.low + D.close) / 3
    def av(start):
        x = (D.index >= start) & (D.index <= dprev); return float((tp[x] * D.volume[x]).sum() / D.volume[x].sum()) if D.volume[x].sum() > 0 else np.nan
    piv = [D.low.values[k] for k in range(5, len(D) - 5) if D.low.values[k] == D.low.values[k - 5:k + 6].min() and D.index[k] >= dprev - pd.Timedelta(days=365) and D.index[k] <= dprev - pd.Timedelta(days=7)]
    rv = np.log(D.close).diff().iloc[-21:-1].std() * np.sqrt(252)
    for tf, X in (('D', D), ('4h', H4)):
        rg, lv, at, fl = (rgD, lvD, atD, flD) if tf == 'D' else run_state_machine(X)
        if len(X) < 60 or rg[-1] != 1 or rg[-2] != 1: continue
        i = len(X) - 1; L = lv[i - 1]; a = at[i - 1]; o, hi, lo, c, v = (X[k].values[i] for k in ('open', 'high', 'low', 'close', 'volume'))
        rej = lo <= L + .25 * a and c > L; dist = (c - L) / a
        if not rej and not (0 <= dist <= 1.0): continue
        fb = [j for j, sg in fl if sg == 1 and j <= i]; lf = fb[-1] if fb else None
        clv = (c - lo) / (hi - lo) if hi > lo else np.nan; rvol = v / X.volume.values[i - 20:i].mean(); ext = (X.high.values[lf:i].max() - L) / a if lf is not None and lf < i else np.nan
        age = i - lf if lf is not None else np.nan; pv = any(abs(p - L) <= .5 * datr for p in piv)
        ytd = av(pd.Timestamp('2026-01-01')); mon = av(pd.Timestamp('2026-12-01'))
        r = dict(tk=s, tf=tf, status='REJECTED TODAY' if rej else 'near vector', close=c, vector=L, dist_atr=dist, CLV=clv, RVOL=rvol, EXT=ext, AGE=age, PIVOT=pv,
                 YTDVWAP=abs(ytd - L) <= .5 * datr if np.isfinite(ytd) else False, MONVWAP=abs(mon - L) <= .5 * datr if np.isfinite(mon) else False, rv20=rv, iv_needed=rv + C['D_VRP'][1])
        if tf == 'D':
            pre = [('big run before pullback', ext >= C['D_EXT'][1]), ('pivot low at vector', pv), ('QQQ daily bear', QBEAR)]
            bar = [('close near high', clv >= C['D_CLV'][1]), ('volume', rvol >= C['D_RVOL'][1])] if rej else []
        else:
            pre = [('young trend', age <= C['4h_AGE'][0]), ('YTD VWAP at vector', r['YTDVWAP']), ('month VWAP at vector', r['MONVWAP'])]
            bar = [('close near high', clv >= C['4h_CLV'][1])] if rej else []
        r['met'] = ', '.join(k for k, ok in pre + bar if ok); r['n_met'] = sum(ok for _, ok in pre + bar); rows.append(r)
S = pd.DataFrame(rows).sort_values(['status', 'n_met'], ascending=[False, False]); S.to_csv(OUT, index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 90); print('QQQ daily vector bear today:', QBEAR)
print(S[['tk', 'tf', 'status', 'close', 'vector', 'dist_atr', 'n_met', 'met', 'iv_needed']].round(3).to_string(index=False))
