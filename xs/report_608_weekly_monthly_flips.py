"""Report 608 (Dec 2 2026, Rey: 'try weekly or monthly flips on small caps: if quick flips are the main thing it won't work, but if you can catch the whole move it may'). DECLARED BEFORE RESULTS.
Hypothesis (his): the sub-$5 edge is partly a speed edge (daily flips catch the early burst, reach 3+ ATR within days); if instead moves persist for weeks, a slower vector (weekly / monthly bars) catches more of the move per trade and cuts cost drag. Mechanism for failure: a slow flip confirms after the burst is over, so entry is late and the exit gives back the gains (reports 592-595: heavy-tailed, early-peaking).
Method, identical across timeframes (like-for-like, so the daily line is the control): wide daily OHLCV (1,656 names, Jan 2018 - Nov 2026) resampled to W-FRI weekly and month-end monthly bars; daily_small.run_state_machine on each; long flip = reg 1 and prior != 1 at a bar CLOSE; entry NEXT bar open; exit = vector only (first later bar closing reg != 1) at the next open; open trades dropped; no stop, no time exit.
Gate at the flip (point in time, from the last completed DAILY bar on or before the flip bar): close < $5, 20d median dollar volume >= $500k, daily ATRP >= 6.65% (the live high-vol gate), so the same stocks/regime are compared.
Cost 1.0% round trip (daily and weekly) declared; also report gross. Read by era: 2018 | 2019-21 | 2022-23 | 2024-26 (train 2019-21, test the rest), date-clustered t. Metrics: n, mean net, median net, win%, mean peak (max high / entry), CAPTURE = mean gross / mean peak, mean hold in calendar days, trades per year.
Claim bar: net mean > daily control, same sign in train and test, test cluster t >= 2.8 and positive in 22-23 and 24-26. Monthly will have almost no 2019-21 flips (warm-up); say so. Also: does the weekly/monthly bull state AS A FILTER on the daily flips help (daily flip while weekly vector is bull vs bear)? Same bar. 
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS
W = pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl', 'rb')); COST = .01; CUT = .06653153
AG = dict(open='first', high='max', low='min', close='last', volume='sum')
def eraof(y): return '2018' if y <= 2018 else '2019-21' if y <= 2021 else '2022-23' if y <= 2023 else '2024-26'
rows = []; WK = {}
for tk, q in W.items():
    q = q[['open', 'high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]
    if len(q) < 300: continue
    q.index = pd.to_datetime(q.index)
    rd, ld, ad, _ = DS.run_state_machine(q.assign(datetime=q.index)); dd = pd.DataFrame(dict(px=q.close.values, atrp=ad / q.close.values, dv=(q.close * q.volume).rolling(20).median().values), index=q.index)
    wb = q.resample('W-FRI').agg(AG).dropna(subset=['close']); wreg = None
    for tf, B in (('D', q), ('W', wb), ('M', q.resample('ME').agg(AG).dropna(subset=['close']))):
        if len(B) < 40: continue
        reg, lev, atr, _ = DS.run_state_machine(B.assign(datetime=B.index)); reg = np.asarray(reg); n = len(B); O = B.open.values; H = B.high.values; C = B.close.values; ix = B.index
        if tf == 'W': WK[tk] = pd.Series(reg, index=ix)
        i = 14
        while i < n - 2:
            if reg[i] == 1 and reg[i - 1] != 1:
                j = i + 1
                while j < n - 1 and reg[j] == 1: j += 1
                closed = j < n - 1 and reg[j] != 1
                if closed:
                    g = dd.loc[:ix[i]]; g = g.iloc[-1] if len(g) else None
                    if g is not None and g.px < 5 and g.dv >= 5e5 and g.atrp >= CUT:
                        en = O[i + 1]; ex = O[j + 1]; rows.append(dict(tk=tk, tf=tf, t=ix[i], day=ix[i], gross=ex / en - 1, peak=H[i + 1:j + 1].max() / en - 1, hold=(ix[j + 1] - ix[i + 1]).days))
                i = j if closed else n
            else: i += 1
T = pd.DataFrame(rows); T['net'] = T.gross - COST; T['era'] = T.t.dt.year.map(eraof); T['yr'] = T.t.dt.year; T.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/t608.pkl'); pickle.dump(WK, open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wk608.pkl', 'wb'))
def ct(g):
    if len(g) < 8: return np.nan
    return sm.OLS(g.net.values, np.ones(len(g))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day.dt.to_period('W'))[0]}).tvalues[0]
def line(g, lab):
    if len(g) == 0: return f'  {lab:<9} n 0'
    return f'  {lab:<9} n {len(g):5d}  gross {g.gross.mean()*100:+7.2f}%  net {g.net.mean()*100:+7.2f}% (t {ct(g):+4.1f})  med {g.net.median()*100:+7.2f}%  win {(g.net>0).mean()*100:3.0f}%  peak {g.peak.mean()*100:6.1f}%  capture {g.gross.mean()/g.peak.mean()*100 if g.peak.mean()>0 else np.nan:4.0f}%  hold {g.hold.mean():5.0f}d'
print('trades', T.groupby('tf').size().to_dict(), '| years', T.groupby(['tf', 'yr']).size().unstack(0).fillna(0).astype(int).to_dict())
for tf, nm in (('D', 'DAILY (control)'), ('W', 'WEEKLY'), ('M', 'MONTHLY')):
    S = T[T.tf == tf]; print(f'\n===== {nm}  ({len(S)/ (T.t.dt.year.nunique()):.0f} trades/yr)'); print(line(S, 'ALL'))
    for e in ('2018', '2019-21', '2022-23', '2024-26'): print(line(S[S.era == e], e))
    for y in range(2018, 2027): 
        g = S[S.yr == y]
        if len(g): print(f'   {y}: n {len(g):4d} net {g.net.mean()*100:+7.2f}% med {g.net.median()*100:+6.2f}%')
# daily flips filtered by weekly vector state at the flip
D = T[T.tf == 'D'].copy(); st = []
for tk, d in zip(D.tk, D.t):
    s = WK.get(tk); 
    if s is None: st.append(np.nan); continue
    k = s.index.searchsorted(d, side='left') - 1      # last COMPLETED weekly bar before the flip day
    st.append(float(s.iloc[k] == 1) if k >= 0 else np.nan)
D['wbull'] = st; print('\n===== DAILY flips split by weekly vector state (last completed week): bull vs bear'); 
for lab, g in (('wk BULL', D[D.wbull == 1]), ('wk BEAR', D[D.wbull == 0])):
    print(line(g, lab)); [print(line(g[g.era == e], '  ' + e)) for e in ('2018', '2019-21', '2022-23', '2024-26')]
