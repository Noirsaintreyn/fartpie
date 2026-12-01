"""Report 587 (Dec 1 2026): Rey: "1h 4h d" for the EMA ribbon alignment (586 was daily). DECLARED BEFORE RESULTS. Same rules as 586 (V1 close>20>50>100>200, V2 close>20>50, V3 = V2 + vector bull; SMA on close; entry next bar open after the first true bar following >=10 false bars; exit next bar open after the condition is false; price < $5).
Data: lowpx_1h_3y.pkl = 317 low-priced names, 1h RTH bars 2023-12..2026-11-13 (3 years: no 2019-21 train, so results are by year, no fitting; survivorship of this list unknown). 4h = 09:30-13:30 and 13:30-16:00 bins from the same bars. Liquidity gate: 20-bar median $vol >= $75k (1h) / $250k (4h).
Costs excluded: on sub-$5 names a market-order round trip can eat 1-3%; mean trades below ~+2% are not tradable.
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from vector_pine import run_state_machine
D = pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/lowpx_1h_3y.pkl'); R = []
def prep(q, tf):
    q = q.copy(); q.columns = [c.lower() for c in q.columns]; q.index = pd.DatetimeIndex(q.index).tz_localize(None) if q.index.tz is None else q.index.tz_localize(None)
    if tf == '4h': q = q.resample('4h', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
    return q
for tf, dvmin in (('1h', 75e3), ('4h', 250e3)):
    for tk, q0 in D.items():
        q = prep(q0, tf); q = q[q.close > 0]
        if len(q) < 300: continue
        c = q.close; o = q.open.values; h = q.high.values; cv = c.values; m = {n: c.rolling(n).mean().values for n in (20, 50, 100, 200)}; dv = (c * q.volume).rolling(20).median().values
        try: reg = run_state_machine(q.assign(datetime=q.index))[0]
        except Exception: continue
        s = (cv > m[20]) & (m[20] > m[50]); cond = {'V1': s & (m[50] > m[100]) & (m[100] > m[200]), 'V2': s, 'V3': s & (reg == 1)}
        for v, cd in cond.items():
            cd = np.where(np.isnan(m[200]), False, cd); i = 200
            while i < len(cv) - 2:
                if cd[i] and not cd[i - 10:i].any() and cv[i] < 5 and dv[i] >= dvmin:
                    j = i + 1
                    while j < len(cv) - 1 and cd[j]: j += 1
                    if j >= len(cv) - 1: break
                    e, x = o[i + 1], o[j + 1]
                    if e > 0: R.append(dict(tf=tf, v=v, yr=q.index[i].year, r=x / e - 1, pk=h[i + 1:j + 1].max() / e - 1, bars=j - i, mo=q.index[i].to_period('M')))
                    i = j
                i += 1
G = pd.DataFrame(R)
def st(x):
    if len(x) < 10: return f'n{len(x):5d} (too few)'
    w, l = x.r[x.r > 0], x.r[x.r <= 0]; pf = w.sum() / -l.sum() if len(l) and l.sum() else np.nan
    return f'n{len(x):5d} win {len(w)/len(x)*100:3.0f}%  mean {x.r.mean()*100:+5.1f}%  med {x.r.median()*100:+5.1f}%  avgW {w.mean()*100 if len(w) else 0:+4.0f}% avgL {l.mean()*100 if len(l) else 0:+4.0f}%  PF {pf:4.2f}  held med {x.bars.median():3.0f} bars'
rng = np.random.default_rng(587)
for tf in ('1h', '4h'):
    for v in ('V1', 'V2', 'V3'):
        X = G[(G.tf == tf) & (G.v == v)]; print(f'\n=== {tf} {v} ===')
        for y in (2023, 2024, 2025, 2026): print(f'  {y}  {st(X[X.yr == y])}')
        byM = {k: g for k, g in X.groupby('mo')}; mos = list(byM); bs = [pd.concat([byM[k] for k in rng.choice(mos, len(mos))]).r.mean() for _ in range(500)]
        print(f'  ALL  {st(X)}\n  mean CI [{np.percentile(bs,2.5)*100:+.1f}%, {np.percentile(bs,97.5)*100:+.1f}%]')
