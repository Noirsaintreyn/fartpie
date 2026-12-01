"""Report 585 (Dec 1 2026): Rey: "can we establish a floor after a drop, decide where the bottom is / extended, overreaction". DECLARED BEFORE RESULTS.
Mechanism: a collapse is an overreaction when forced/panic selling pushes price far below its own recent mean (extension) on a volume climax; the climax day's low and an ATR-multiple below the close are where exhaustion should stop it. Without a climax the sellers are not done.
Event: close < $5, drop DD60 <= -50% (close / prior-60d high), extension E = (EMA20 - close)/ATR14 >= 3, first such day after 20 sessions without one, $vol (20d median) >= $1M.
Outcome (no time holds): from the event close, run until the vector goes bull (first reg==1) or data ends; MIN = lowest low in that window. Candidate floors: F_k = close - k*ATR14 (k=1,2,3); F_cap = low of the climax day (VOLR>=3 within last 3 sessions, else none); F_20 = lowest low of prior 20 sessions.
Report: share of events where MIN undercuts the floor (a good floor is rarely undercut), median/p75 further drop to MIN, by E bucket and climax yes/no. Frozen: E buckets 3-4, 4-6, 6+. Train 2019-21 / test 2018 + 2022+. Month-block bootstrap on climax-minus-no climax undercut rate of F_cap vs F_1.
"""
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from vector_pine import run_state_machine
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl'); R = []
for tk, q in D.items():
    if tk in ('SPY', 'QQQ', 'IWM') or q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index)
    if len(q) < 200 or q.close.min() > 5: continue
    c, h, l, v = q.close.values, q.high.values, q.low.values, q.volume.values.astype(float); pc = np.r_[np.nan, c[:-1]]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)]); atr = pd.Series(tr).rolling(14).mean().values; ema = pd.Series(c).ewm(span=20, adjust=False).mean().values
    dd = c / pd.Series(h).shift().rolling(60, min_periods=40).max().values - 1; E = (ema - c) / atr; dv = pd.Series(c * v).rolling(20).median().values; volr = v / pd.Series(v).shift().rolling(20).mean().values
    try: reg = run_state_machine(q.assign(datetime=q.index))[0]
    except Exception: continue
    last = -99
    for i in range(80, len(c) - 1):
        if not (c[i] < 5 and dd[i] <= -.5 and E[i] >= 3 and dv[i] >= 1e6) or i - last < 20: continue
        last = i; j = i + 1
        while j < len(c) and reg[j] != 1: j += 1
        cens = j >= len(c); mn = l[i + 1:min(j + 1, len(c))].min()
        k = [m for m in (i, i - 1, i - 2) if volr[m] >= 3]; cap = l[k[0]] if k else np.nan
        R.append(dict(tk=tk, d=q.index[i], yr=q.index[i].year, E=E[i], cens=cens, mn=mn / c[i] - 1, F1=-atr[i] / c[i], F2=-2 * atr[i] / c[i], F3=-3 * atr[i] / c[i], Fcap=cap / c[i] - 1 if k else np.nan, F20=l[i - 20:i].min() / c[i] - 1, clim=int(bool(k))))
G = pd.DataFrame(R); G['eb'] = pd.cut(G.E, [3, 4, 6, 99], labels=['3-4', '4-6', '6+'], right=False); G['mo'] = G.d.dt.to_period('M')
print(f'events {len(G)} | censored (never went bull) {G.cens.mean():.0%} | climax share {G.clim.mean():.0%} | by yr {G.yr.value_counts().sort_index().to_dict()}')
def rep(X, lab):
    if len(X) < 10: return print(f'  {lab:22} n{len(X)} (too few)')
    u = lambda f: (X.mn[X[f].notna()] < X[f].dropna()).mean() * 100 if X[f].notna().any() else float('nan')
    print(f'  {lab:22} n{len(X):4d} further drop med {X.mn.median()*100:+4.0f}% p75-worst {X.mn.quantile(.25)*100:+4.0f}% | undercut: -1ATR {u("F1"):3.0f}% -2ATR {u("F2"):3.0f}% -3ATR {u("F3"):3.0f}% capLow {u("Fcap"):3.0f}% (n{X.Fcap.notna().sum()}) low20 {u("F20"):3.0f}%')
for nm, m in (('TRAIN 2019-21', G.yr.between(2019, 2021)), ('TEST 2018+2022+', (G.yr == 2018) | (G.yr >= 2022))):
    print(f'\n== {nm} =='); X = G[m]; rep(X, 'all')
    for b in ['3-4', '4-6', '6+']: rep(X[X.eb == b], f'E {b}')
    rep(X[X.clim == 1], 'climax day'); rep(X[X.clim == 0], 'no climax')
T = G[(G.yr == 2018) | (G.yr >= 2022)]; byM = {m: g for m, g in T.groupby('mo')}; mos = list(byM); rng = np.random.default_rng(585)
def f(df): a = df[df.clim == 1]; b = df[df.clim == 0]; return (a.mn < a.Fcap).mean() - (b.mn < b.F1).mean()
pt = f(T); bs = [f(pd.concat([byM[m] for m in rng.choice(mos, len(mos))])) for _ in range(500)]
print(f'\nTEST: capLow undercut rate (climax events) minus -1ATR undercut rate (no-climax): {pt*100:+.1f} pts CI [{np.percentile(bs,2.5)*100:+.1f},{np.percentile(bs,97.5)*100:+.1f}]')
print('\nBy era (test), further drop median and capLow undercut:')
for e, m in (('2018', T.yr == 2018), ('2022', T.yr == 2022), ('2023-25', T.yr.between(2023, 2025)), ('2026', T.yr == 2026)): rep(T[m], e)
