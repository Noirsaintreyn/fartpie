"""Report 607 (Dec 2 2026, Rey: 'backtest the 1h and 4h flips by grade'). DECLARED BEFORE RESULTS.
Data: lowpx_1h_3y.pkl (317 low-price names, 1h RTH bars, Dec 2023 - Nov 2026, ~3 years); 4h bars built the bot's way (origin 09:30, 4h: 09:30-13:30 and 13:30-16:00). NO 2019-21 intraday history exists, so there is no train/test split: the grade CUTS are the daily 2019-21 cuts (ATRP 6.65%, VOLR 1.73, BODY 0.936) which are out-of-sample to these 3 years; results are read by calendar year (2024 | 2025 | 2026 YTD) and must hold the SAME ORDER in each year to count.
Signal: bot's own definition: daily_small.run_state_machine on the tf bars, long flip = reg[i]==1 & reg[i-1]!=1 at bar i close. Entry = next bar open; exit = vector only: the first later bar closing with reg!=1, exit next bar open (no stop, no time exit). Open trades at the data end dropped.
Gate (as the live watch): price < $5, 20d median dollar volume >= $500k, daily ATRP >= 6.65% on the PRIOR completed session (daily built from the 1h bars, same state machine). 
Grade = flip_card.tags on the signal bar exactly as the live card: HA (bar ATR/close > 6.65%), V (bar volume > 1.73 x prior-20-bar mean), F (|close-open|/ATR14 > 0.936); grade A=3 tags, B=2, C=1, D=0. These cuts are UNCALIBRATED on 1h/4h bars (the live cards say so), so expect HA to almost never fire: also report each tag alone.
Costs: net of a 1.0% round trip (sub-$5 spread + slippage, declared up front); gross also shown. Hypothesis H: more tags = better, monotone in every year. Also compare vs ALL flips of that tf. Date-clustered t-stats. Secondary split: daily vector BEAR (flip inside a daily downtrend, as the alert text) vs not.
Bar to claim a grade matters: monotone A>B>C>D in mean net return in all three years AND A vs D cluster t >= 2 pooled. Otherwise: no.
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings, json; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT)
import daily_small as DS
CUTS = json.load(open(WT + '/flip_card_cuts.json')); COST = 0.01
P = pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/lowpx_1h_3y.pkl', 'rb'))
def clean(d):
    d = d.copy(); d.columns = [c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); d = d[~d.index.duplicated()].sort_index(); return d.dropna(subset=['close'])
def bars(x, rule): return x.resample(rule, origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
def atrs(q):
    pc = q.close.shift(); return pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
rows = []
for tk, raw in P.items():
    x = clean(raw)
    if len(x) < 500: continue
    D = x.resample('1D').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
    if len(D) < 160: continue
    rd, ld, ad, _ = DS.run_state_machine(D.assign(datetime=D.index)); dd = pd.DataFrame(dict(reg=rd, atrp=ad / D.close.values, dv=(D.close * D.volume).rolling(20).median().values, px=D.close.values), index=D.index).shift(1)   # prior completed session
    for tf, rule in (('1h', '1h'), ('4h', '4h')):
        q = bars(x, rule) if tf == '4h' else x[['open', 'high', 'low', 'close', 'volume']]
        if len(q) < 120: continue
        reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); reg = np.asarray(reg); n = len(q); O = q.open.values; C = q.close.values; Hh = q.high.values; Ll = q.low.values; V = q.volume.values.astype(float)
        a14 = atrs(q).values; vm = pd.Series(V).rolling(20).mean().shift(1).values; i = 60
        while i < n - 2:
            if reg[i] == 1 and reg[i - 1] != 1:
                d0 = q.index[i].normalize(); g = dd.loc[:d0].iloc[-1] if d0 >= dd.index[0] else None
                j = i + 1
                while j < n - 1 and reg[j] == 1: j += 1
                closed = j < n - 1 and reg[j] != 1
                if closed and g is not None and g.px < DS.MAX_PX and g.dv >= DS.MIN_DV and g.atrp >= CUTS['ATRP']:
                    en = O[i + 1]; ex = O[j + 1]; atrp = atr[i] / C[i]; volr = V[i] / vm[i] if vm[i] > 0 else np.nan; body = abs(C[i] - O[i]) / a14[i] if a14[i] > 0 else np.nan
                    t = dict(HA=bool(atrp > CUTS['ATRP']), V=bool(volr > CUTS['VOLR']), F=bool(body > CUTS['BODY'])); pts = sum(t.values())
                    rows.append(dict(tk=tk, tf=tf, t=q.index[i], day=q.index[i].normalize(), gross=ex / en - 1, peak=Hh[i + 1:j + 1].max() / en - 1, bars=j - i, pts=pts, grade='ABCD'[3 - pts], dbear=bool(g.reg != 1), **t))
                i = j if closed else n
            else: i += 1
T = pd.DataFrame(rows); T['net'] = T.gross - COST; T['yr'] = T.t.dt.year; T.to_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/t607.pkl')
def ct(g, col='net'):
    if len(g) < 8: return np.nan
    f = sm.OLS(g[col].values, np.ones(len(g))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}); return f.tvalues[0]
def line(g, lab):
    return f'  {lab:<10} n {len(g):4d}  gross {g.gross.mean()*100:+6.2f}%  net {g.net.mean()*100:+6.2f}% (t {ct(g):+4.1f})  median net {g.net.median()*100:+6.2f}%  win(net>0) {(g.net>0).mean()*100:3.0f}%  peak {g.peak.mean()*100:5.1f}%  bars {g.bars.mean():4.1f}'
print(f'trades {len(T)}; per tf {T.groupby("tf").size().to_dict()}; names {T.tk.nunique()}; years {T.groupby("yr").size().to_dict()}')
for tf in ('1h', '4h'):
    S = T[T.tf == tf]; print(f'\n===== {tf}: ALL flips'); print(line(S, 'ALL'))
    print(' by grade (pooled):'); [print(line(S[S.grade == g], g)) for g in 'ABCD']
    print(' by grade and year (net mean, n):'); 
    for g in 'ABCD': print(f'  {g}: ' + '  '.join(f"{y}: {S[(S.grade==g)&(S.yr==y)].net.mean()*100:+6.2f}% (n {((S.grade==g)&(S.yr==y)).sum():3d})" for y in (2024, 2025, 2026)))
    print(' tags alone, ON vs OFF (net mean, n):'); 
    for tg in ('HA', 'V', 'F'): print(f'  {tg}: ON {S[S[tg]].net.mean()*100:+6.2f}% (n {S[tg].sum()}) | OFF {S[~S[tg]].net.mean()*100:+6.2f}% (n {(~S[tg]).sum()})  by year ON-OFF: ' + '  '.join(f"{y}: {(S[S[tg]&(S.yr==y)].net.mean()-S[(~S[tg])&(S.yr==y)].net.mean())*100:+5.2f}" for y in (2024, 2025, 2026)))
    hi = S[S.pts >= 2]; lo = S[S.pts <= 1]; print(f'  grade A+B vs C+D: {hi.net.mean()*100:+.2f}% (n {len(hi)}) vs {lo.net.mean()*100:+.2f}% (n {len(lo)}); by year ' + '  '.join(f"{y}: {hi[hi.yr==y].net.mean()*100:+.2f}|{lo[lo.yr==y].net.mean()*100:+.2f}" for y in (2024, 2025, 2026)))
    print(' daily vector BEAR at the flip vs not:'); print(line(S[S.dbear], 'dbear')); print(line(S[~S.dbear], 'notbear'))
