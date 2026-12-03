"""Report 610 (Dec 2 2026, Rey: 'should we use the ATR as trails and the vector as full close'). DECLARED BEFORE RESULTS.
Population = report 608 DAILY control exactly: wide daily universe (1,656 names, 2018-2026), long flip at the daily close, live gate (px<$5, 20d median $vol>=500k, ATRP>=6.65%), entry next open, vector exit (first close with reg!=1, exit next open), 1% round-trip cost on the whole position.
Variants (position = 1 unit, ATR trail = highest high since entry minus k x ATR14 of the CURRENT bar; checked on each bar after entry; if the bar's low <= trail: fill at min(open, trail); k in {2,3,4}, three looks, no tuning beyond these):
 V  = vector only (control, the 608 daily line).
 T  = trail only, full exit on the trail (vector still exits if it comes first).
 H  = Rey's idea: trail closes HALF the position, the vector closes the rest (if the vector comes first, all exits there). Return = 0.5 x trail leg + 0.5 x vector leg.
Mechanism for: the vector level ratchets only on its own geometry, a volatility-scaled trail locks gains faster after a spike, cutting the give-back (capture 29%, median -11%, 2020-heavy tail). Mechanism against: heavy tail with early peaking means the runners that pay the average are exactly the ones with 2-3 ATR pullbacks; a trail cuts them and the re-entry never comes (no re-entry is modelled).
Read: paired per-trade difference vs V (same flip), by era 2018 | 2019-21 (train) | 2022-23 | 2024-26, date-clustered t; also mean net, median, win, capture (gross/peak), hold. Bar: positive paired difference in train AND test eras 22-23 and 24-26, test cluster t >= 2.8 (3 variants x 2 = 6 looks). Mean and median both reported because a trail trades mean for median.
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS
W = pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl', 'rb')); COST = .01; CUT = .06653153; KS = (2, 3, 4)
def eraof(y): return '2018' if y <= 2018 else '2019-21' if y <= 2021 else '2022-23' if y <= 2023 else '2024-26'
rows = []
for tk, q in W.items():
    q = q[['open', 'high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]
    if len(q) < 300: continue
    reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); reg = np.asarray(reg); atr = np.asarray(atr); n = len(q); O = q.open.values; H = q.high.values; Lo = q.low.values; C = q.close.values; ix = q.index
    dv = (q.close * q.volume).rolling(20).median().values; i = 14
    while i < n - 2:
        if reg[i] == 1 and reg[i - 1] != 1:
            j = i + 1
            while j < n - 1 and reg[j] == 1: j += 1
            closed = j < n - 1 and reg[j] != 1
            if closed and C[i] < 5 and dv[i] >= 5e5 and atr[i] / C[i] >= CUT:
                en = O[i + 1]; vx = O[j + 1] / en - 1; r = dict(tk=tk, t=ix[i], day=ix[i], V=vx, peak=H[i + 1:j + 1].max() / en - 1, hold=(ix[j + 1] - ix[i + 1]).days)
                for k in KS:
                    hh = -1; tx = None
                    for m in range(i + 1, j + 1):                       # bars held; vector exit happens at O[j+1]
                        hh = max(hh, H[m]); tr = hh - k * atr[m]
                        if m > i + 1 and Lo[m] <= tr: tx = min(O[m], tr) / en - 1; break    # trail armed from the 2nd held bar
                    r[f'T{k}'] = tx if tx is not None else vx; r[f'H{k}'] = 0.5 * (tx if tx is not None else vx) + 0.5 * vx; r[f'hit{k}'] = tx is not None
                rows.append(r)
            i = j if closed else n
        else: i += 1
T = pd.DataFrame(rows); T['era'] = T.t.dt.year.map(eraof); T.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/t610.pkl')
def ct(x, g): return sm.OLS(x, np.ones(len(x))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g)[0]}).tvalues[0] if len(x) > 8 else np.nan
def summ(g, col, lab):
    net = g[col] - COST; d = g[col] - g.V
    return f'  {lab:<4} n {len(g):4d} net {net.mean()*100:+7.2f}% med {net.median()*100:+7.2f}% win {(net>0).mean()*100:3.0f}%  capture {g[col].mean()/g.peak.mean()*100:4.0f}%  paired diff vs V {d.mean()*100:+7.2f}pp (t {ct(d.values, g.day.dt.to_period("W")):+4.1f})'
print('flips', len(T), '| by era', T.era.value_counts().to_dict(), '| vector mean hold', round(T.hold.mean()), 'days')
for e in ('ALL', '2018', '2019-21', '2022-23', '2024-26'):
    g = T if e == 'ALL' else T[T.era == e]; print(f'\n===== {e} (n {len(g)})'); print(summ(g, 'V', 'V'))
    for k in KS: print(summ(g, f'T{k}', f'T{k}') + f'   trail hit {g[f"hit{k}"].mean()*100:3.0f}%'); print(summ(g, f'H{k}', f'H{k}'))
