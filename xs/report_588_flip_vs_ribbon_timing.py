"""Report 588 (Dec 1 2026): Rey: "flips where it's about to pass, or flips when the EMAs are about to flip". DECLARED BEFORE RESULTS.
Mechanism: the vector level is the last supply; EMAs rolling over to bull mean the average holder cohort has stopped losing. A flip into converging EMAs (SMA20 just under SMA50, close > 20) has the cohort cross-over supplying the push; a flip into an already-stacked ribbon is late; a flip with price far below the 50 has the 20/50 as overhead supply.
Part A (flip day, sub-$5 daily vector flips, flips517.pkl): ribbon state at the flip close: ALIGNED close>20>50; ABOUT (close>20, 20<50 but within 3% of it, 20 rising); FAR (everything else). Metrics: reach+20% (PEAK), median vector exit r, giveback. Test 2022+ (2018 absent), month-block bootstrap ABOUT-minus-others.
Part B (before the flip, "about to pass"): bear-vector days with close within 5% below the level and close > SMA20, first after 10 days without; split by ribbon (ABOUT vs other). Entry next open. Exit by signal only: the vector flips bull (exit next open) or the thesis fails (close < lowest low of the prior 20 sessions, exit next open). Report win %, mean/median trade, P(flip before fail), by era, test 2018+2022+.
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from vector_pine import run_state_machine
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl'); f = pd.read_pickle(S + 'flips517.pkl'); f['d'] = pd.to_datetime(f.d)
def ribbon(c):
    m20, m50 = c.rolling(20).mean(), c.rolling(50).mean(); al = (c > m20) & (m20 > m50); ab = (c > m20) & (m20 < m50) & (m20 / m50 - 1 > -.03) & (m20 > m20.shift(3))
    return pd.Series(np.select([al, ab], ['ALIGNED', 'ABOUT'], 'FAR'), index=c.index).where(m50.notna())
rows = []; B = []
for tk, q in D.items():
    if tk in ('SPY', 'QQQ', 'IWM') or q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index)
    if len(q) < 120 or q.close.min() > 5: continue
    rb = ribbon(q.close); g = f[f.tk == tk]
    if len(g): rows.append(g.assign(rb=g.d.map(rb)))
    c = q.close.values; o = q.open.values; l = q.low.values; sma20 = q.close.rolling(20).mean().values; dv = (q.close * q.volume).rolling(20).median().values
    try: reg, lev, atr, _ = run_state_machine(q.assign(datetime=q.index))
    except Exception: continue
    cond = (reg != 1) & (lev == lev) & (lev > c) & (lev / c - 1 <= .05) & (c > sma20) & (c < 5) & (dv >= 5e5); i = 60
    while i < len(c) - 2:
        if cond[i] and not cond[i - 10:i].any() and rb.iat[i] == rb.iat[i]:
            lo20 = l[i - 20:i].min(); j = i + 1
            while j < len(c) - 1 and reg[j] != 1 and c[j] >= lo20: j += 1
            if j >= len(c) - 1: break
            B.append(dict(yr=q.index[i].year, rb=rb.iat[i], ok=int(reg[j] == 1), r=o[j + 1] / o[i + 1] - 1, mo=q.index[i].to_period('M'))); i = j
        i += 1
G = pd.concat(rows).dropna(subset=['rb']); G['gb'] = G.PEAK - G.r; T = G[G.yr >= 2022].copy(); T['mo'] = T.d.dt.to_period('M')
def sa(x): return f'n{len(x):4d} reach20/50 {(x.PEAK>=.2).mean()*100:3.0f}/{(x.PEAK>=.5).mean()*100:3.0f}%  exit med {x.r.median()*100:+4.0f}% mean {x.r.mean()*100:+4.0f}%  giveback med {x.gb.median()*100:3.0f}%' if len(x) >= 10 else f'n{len(x)} (few)'
print('=== A: vector FLIP day, ribbon state ===')
for e, m in (('2019-21 train', G.yr <= 2021), ('2022', G.yr == 2022), ('2023-25', G.yr.between(2023, 2025)), ('2026', G.yr == 2026)):
    for s in ('ABOUT', 'ALIGNED', 'FAR'): print(f'  {e:14} {s:8} {sa(G[m & (G.rb == s)])}')
byM = {k: g for k, g in T.groupby('mo')}; mos = list(byM); rng = np.random.default_rng(588)
def d(df): a, b = df[df.rb == 'ABOUT'], df[df.rb != 'ABOUT']; return np.array([(a.PEAK >= .2).mean() - (b.PEAK >= .2).mean(), a.r.median() - b.r.median()])
pt = d(T); bs = np.array([d(pd.concat([byM[k] for k in rng.choice(mos, len(mos))])) for _ in range(500)])
print(f'  TEST ABOUT minus others: reach20 {pt[0]*100:+.1f}pts CI [{np.percentile(bs[:,0],2.5)*100:+.1f},{np.percentile(bs[:,0],97.5)*100:+.1f}] | median exit {pt[1]*100:+.1f}pts CI [{np.percentile(bs[:,1],2.5)*100:+.1f},{np.percentile(bs[:,1],97.5)*100:+.1f}]')
B = pd.DataFrame(B)
def sb(x): return f'n{len(x):5d} flips-first {x.ok.mean()*100:3.0f}%  win {(x.r>0).mean()*100:3.0f}%  mean {x.r.mean()*100:+5.1f}% med {x.r.median()*100:+5.1f}%' if len(x) >= 10 else f'n{len(x)} (few)'
print('\n=== B: BEFORE the flip (bear, within 5% under level, close>SMA20): vector flips before the 20d low breaks ===')
for e, m in (('2019-21 train', B.yr.between(2019, 2021)), ('2018', B.yr == 2018), ('2022', B.yr == 2022), ('2023-25', B.yr.between(2023, 2025)), ('2026', B.yr == 2026)):
    for s in ('ABOUT', 'other'): print(f'  {e:14} {s:6} {sb(B[m & ((B.rb == "ABOUT") if s == "ABOUT" else (B.rb != "ABOUT"))])}')
TB = B[(B.yr == 2018) | (B.yr >= 2022)]; print(f'  TEST all {sb(TB)}')
byM = {k: g for k, g in TB.groupby('mo')}; mos = list(byM); bs = [pd.concat([byM[k] for k in rng.choice(mos, len(mos))]).r.mean() for _ in range(500)]
print(f'  TEST mean trade CI [{np.percentile(bs,2.5)*100:+.1f}%, {np.percentile(bs,97.5)*100:+.1f}%]')
