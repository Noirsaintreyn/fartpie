"""Report 586 (Dec 1 2026): Rey: "backtest ema ribbon alignment" (TradingView MA ribbon: SMA 20/50/100/200 on close; he bought SOC 1h when price was above the cluster). DECLARED BEFORE RESULTS.
Mechanism: a bull stack (close > 20 > 50 > 100 > 200) means every holder cohort of the last 20-200 bars is in profit, so overhead supply is gone and dips are bought; the move should persist until the stack breaks.
Data limit: DAILY bars only (1h history for the universe is not stored), so this tests the daily ribbon, not the 1h one he trades; the 1h version needs the Webull 15m store.
Variants: V1 full stack close>20>50>100>200 ; V2 short stack close>20>50 ; V3 = V2 but only when vector regime is bull at the signal (the screened state).
Entry: next open after the first day the condition is true (after >=10 days false). Exit (signal only, no time holds): next open after the first day the condition is false (the ribbon loses alignment). Universe: close < $5, 20d median $vol >= $500k at the signal.
Report: n, win %, mean / median trade, avg win / avg loss, profit factor, peak run-up median; by era (train 2019-21 / test 2018 + 2022+: 2018, 2022, 2023-25, 2026); month-block bootstrap CI of the test-pool mean. Also split V1 by whether it came from a deep drop (DD60 <= -50% in the prior 60 sessions).
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from vector_pine import run_state_machine
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl'); R = []
for tk, q in D.items():
    if tk in ('SPY', 'QQQ', 'IWM') or q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index)
    if len(q) < 260 or q.close.min() > 5: continue
    c = q.close; o = q.open.values; h = q.high.values; cv = c.values; m = {n: c.rolling(n).mean().values for n in (20, 50, 100, 200)}
    dv = (c * q.volume).rolling(20).median().values; dd = (c / q.high.shift().rolling(60, min_periods=40).max() - 1).values
    try: reg = run_state_machine(q.assign(datetime=q.index))[0]
    except Exception: continue
    cond = {'V1': (cv > m[20]) & (m[20] > m[50]) & (m[50] > m[100]) & (m[100] > m[200]), 'V2': (cv > m[20]) & (m[20] > m[50])}
    cond['V3'] = cond['V2'] & (reg == 1)
    for v, cd in cond.items():
        cd = np.where(np.isnan(m[200]), False, cd) if v == 'V1' else np.where(np.isnan(m[50]), False, cd); last_true = -99; i = 200
        while i < len(cv) - 2:
            if cd[i] and not cd[max(i - 10, 0):i].any() and cv[i] < 5 and dv[i] >= 5e5:
                j = i + 1
                while j < len(cv) - 1 and cd[j]: j += 1                                           # j = first day condition false
                if j >= len(cv) - 1: break                                                        # still open: not scored
                e, x = o[i + 1], o[j + 1] if j + 1 < len(o) else np.nan
                if e > 0 and x == x: R.append(dict(v=v, tk=tk, d=q.index[i], yr=q.index[i].year, r=x / e - 1, pk=h[i + 1:j + 1].max() / e - 1, days=j - i, deep=int(np.nanmin(dd[max(i - 60, 0):i + 1]) <= -.5), mo=q.index[i].to_period('M')))
                i = j
            i += 1
G = pd.DataFrame(R)
def st(x):
    if len(x) < 10: return f'n{len(x):4d} (too few)'
    w, l = x.r[x.r > 0], x.r[x.r <= 0]; pf = w.sum() / -l.sum() if len(l) and l.sum() else np.nan
    return f'n{len(x):5d} win {len(w)/len(x)*100:3.0f}%  mean {x.r.mean()*100:+5.1f}%  med {x.r.median()*100:+5.1f}%  avgW {w.mean()*100 if len(w) else 0:+4.0f}% avgL {l.mean()*100 if len(l) else 0:+4.0f}%  PF {pf:4.2f}  peak med {x.pk.median()*100:+4.0f}%  held med {x.days.median():3.0f}d'
rng = np.random.default_rng(586)
for v, lab in (('V1', 'V1 full stack close>20>50>100>200'), ('V2', 'V2 short stack close>20>50'), ('V3', 'V3 short stack + vector bull')):
    X = G[G.v == v]; print(f'\n=== {lab} ===')
    for e, m in (('2019-21 train', X.yr.between(2019, 2021)), ('2018', X.yr == 2018), ('2022', X.yr == 2022), ('2023-25', X.yr.between(2023, 2025)), ('2026', X.yr == 2026)): print(f'  {e:14} {st(X[m])}')
    T = X[(X.yr == 2018) | (X.yr >= 2022)]; print(f'  {"TEST pool":14} {st(T)}')
    byM = {k: g for k, g in T.groupby('mo')}; mos = list(byM); bs = [pd.concat([byM[k] for k in rng.choice(mos, len(mos))]).r.mean() for _ in range(500)]
    print(f'  test mean trade CI [{np.percentile(bs,2.5)*100:+.1f}%, {np.percentile(bs,97.5)*100:+.1f}%]')
X = G[(G.v == 'V1') & ((G.yr == 2018) | (G.yr >= 2022))]; print('\nV1 test pool by prior deep drop:'); print('  from deep drop ', st(X[X.deep == 1])); print('  not deep       ', st(X[X.deep == 0]))
