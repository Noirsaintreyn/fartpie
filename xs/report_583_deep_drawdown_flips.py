"""Report 583 (Dec 1 2026): Rey: "flips after deep drawdowns" (SOC: 1h flip after a ~75% collapse, entry 0.657 vs low 0.475, barely moved) - single out THIS YEAR / current market context,
flip grade x context, and what an average flip at this grade did after a push up. DECLARED BEFORE RESULTS.
Hypothesis (mechanism): after a collapse the vector ratchet sits close to price, so the flip trips on any relief bounce; with no repair of the cause it is a dead-cat bounce, so flips from DEEP drawdowns reach +20/50/100% less often and end (vector exit) lower than other flips, with MORE give-back after a push up.
Data: sub-$5 daily vector flips (flip_history, 1,504, 2019-01..2026-02; flips517.pkl) - NOTE 2018 is absent from this set, so test = 2022+. Exit = the vector exit (r), PEAK = max run-up on the way (no time-based holds).
Definitions (known at the flip close): DD60 = flip close / highest high of the prior 60 sessions - 1; DEEP = DD60 in the worst third (cut from 2019-21). GRADE = A-D from the three price tags (flip_card_cuts.json frozen from 2019-21: ATRP, flip-day volume / 20d mean, candle body / ATR14), A = 3 tags.
Market context: SPY close above / below its 200d mean at the flip date. Give-back = PEAK - r. Errors: month-block bootstrap (1000) on DEEP minus rest.
"""
import pandas as pd, numpy as np, json
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
f = pd.read_pickle(S + 'flips517.pkl'); f['d'] = pd.to_datetime(f.d); D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl'); cuts = json.load(open('flip_card_cuts.json'))
spy = D['SPY'].close; spy.index = pd.DatetimeIndex(spy.index); above = (spy > spy.rolling(200).mean()).astype(float).where(spy.rolling(200).mean().notna())
rows = []
for tk, g in f.groupby('tk'):
    q = D.get(tk)
    if q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index); pc = q.close.shift(); a = pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    x = pd.DataFrame(dict(DD60=q.close / q.high.shift().rolling(60, min_periods=40).max() - 1, VOLR=q.volume / q.volume.shift().rolling(20).mean(), BODY=(q.close - q.open).abs() / a))
    rows.append(g.merge(x, left_on='d', right_index=True))
G = pd.concat(rows).dropna(subset=['DD60', 'VOLR', 'BODY']); G['mk'] = G.d.map(above)
G['pts'] = (G.ATRP > cuts['ATRP']).astype(int) + (G.VOLR > cuts['VOLR']).astype(int) + (G.BODY > cuts['BODY']).astype(int); G['grade'] = [ 'ABCD'[3 - p] for p in G.pts]
tr = G.yr.between(2019, 2021); cut = G.loc[tr, 'DD60'].quantile(1 / 3); G['deep'] = (G.DD60 <= cut).astype(int); G['gb'] = G.PEAK - G.r
G['era'] = np.select([G.yr <= 2021, G.yr == 2022, G.yr <= 2025], ['2019-21 (train)', '2022', '2023-25'], '2026 (to Feb)')
print(f'flips {len(G)} | DD60 deep cut (train worst third) {cut:+.2f} | deep share {G.deep.mean():.2f} | grade dist {G.grade.value_counts().sort_index().to_dict()}')
def st(x):
    if len(x) < 8: return f'n{len(x):4d}  (too few)'
    return f'n{len(x):4d} reach20/50/100 {(x.PEAK>=.2).mean()*100:3.0f}/{(x.PEAK>=.5).mean()*100:3.0f}/{(x.PEAK>=1).mean()*100:3.0f}%  exit mean {x.r.mean()*100:+5.0f}% med {x.r.median()*100:+4.0f}%  giveback med {x.gb.median()*100:3.0f}%  pushed20->ended<=0 {((x.PEAK>=.2)&(x.r<=0)).sum()/max(1,(x.PEAK>=.2).sum())*100:3.0f}%'
def block(lab, m):
    print(f'  {lab}')
    for e in ['2019-21 (train)', '2022', '2023-25', '2026 (to Feb)']:
        for nm, mm in (('DEEP', 1), ('rest', 0)):
            print(f'    {e:16} {nm:4} ' + st(G[m & (G.era == e) & (G.deep == mm)]))
print('\n=== DEEP vs rest, by era ==='); block('all flips', G.deep.notna())
print('\n=== test pool 2022+ , DEEP minus rest (month-block bootstrap 95% CI) ===')
T = G[G.yr >= 2022].copy(); T['mo'] = T.d.dt.to_period('M'); mos = T.mo.unique(); rng = np.random.default_rng(583); byM = {m: g for m, g in T.groupby('mo')}
def diffs(df):
    a, b = df[df.deep == 1], df[df.deep == 0]; return np.array([(a.PEAK >= .2).mean() - (b.PEAK >= .2).mean(), a.r.median() - b.r.median(), a.gb.median() - b.gb.median()])
pt = diffs(T); bs = np.array([diffs(pd.concat([byM[m] for m in rng.choice(mos, len(mos))])) for _ in range(1000)])
for i, nm in enumerate(['reach20 diff', 'median exit diff', 'median giveback diff']): print(f'  {nm:22} {pt[i]*100:+6.1f} pts  CI [{np.percentile(bs[:, i], 2.5)*100:+.1f}, {np.percentile(bs[:, i], 97.5)*100:+.1f}]')
print('\n=== GRADE x DEEP (2022+ test pool) ===')
for gd in 'ABCD':
    for nm, mm in (('DEEP', 1), ('rest', 0)): print(f'  grade {gd} {nm:4} ' + st(T[(T.grade == gd) & (T.deep == mm)]))
print('\n=== market context at the flip (SPY vs 200d), 2022+ ===')
for nm, v in (('SPY above 200d', 1.0), ('SPY below 200d', 0.0)):
    for dn, mm in (('DEEP', 1), ('rest', 0)): print(f'  {nm} {dn:4} ' + st(T[(T.mk == v) & (T.deep == mm)]))
print('\n=== THIS YEAR (2026, flips to Feb 26; later flips not in this file) by grade ===')
Y = G[G.yr == 2026]
for gd in 'ABCD': print(f'  grade {gd} ' + st(Y[Y.grade == gd]))
print('  all     ' + st(Y)); print('  2025 all ' + st(G[G.yr == 2025]))
print('\n=== AVERAGE FLIP AFTER A PUSH UP (PEAK >= +20%), by grade, 2022+ and 2026 ===')
for lab, X in (('2022+', T), ('2026', Y)):
    for gd in 'ABCD':
        p = X[(X.grade == gd) & (X.PEAK >= .2)]
        print(f'  {lab:5} grade {gd} pushed>=20% n{len(p):3d}: median peak {p.PEAK.median()*100 if len(p) else float("nan"):4.0f}%  median exit {p.r.median()*100 if len(p) else float("nan"):+4.0f}%  gave back {p.gb.median()*100 if len(p) else float("nan"):3.0f}% of the run  ended<=0 {(p.r<=0).mean()*100 if len(p) else float("nan"):3.0f}%')
