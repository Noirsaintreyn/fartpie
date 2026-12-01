"""Report 592 (Dec 1 2026): Rey: "for the ATR targets, should we rank them differently by current ATRP or volume at the flip so it is adaptable". DECLARED BEFORE RESULTS.
The ladder = S(x) = P(peak >= x ATR), x in {1,2,3,5,8,13}, sub-$5 daily flips. Candidates to condition on (train 2019-21 terciles/grades, survival fitted on train, scored on test 2022+): FLAT; ATRP tercile; flip-day volume ratio VOLR tercile; candle BODY tercile; price grade A-D; ATRP x VOLR 3x3. Score = summed Brier over x on test, and the spread of P(>=3 ATR) / P(>=8 ATR) across groups on test (a conditioning is only worth showing if it lowers Brier vs FLAT AND the group ordering is the same in train and test).
"""
import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'; f = pd.read_pickle(S + 'flips517.pkl'); f['d'] = pd.to_datetime(f.d); D = pd.read_pickle(S + 'wide_daily_ohlcv.pkl'); cuts = json.load(open('flip_card_cuts.json')); rows = []
for tk, g in f.groupby('tk'):
    q = D.get(tk)
    if q is None: continue
    q = q.dropna(subset=['close']).copy(); q.index = pd.DatetimeIndex(q.index); pc = q.close.shift(); a = pd.concat([q.high - q.low, (q.high - pc).abs(), (q.low - pc).abs()], axis=1).max(axis=1).rolling(14).mean()
    x = pd.DataFrame(dict(VOLR=q.volume / q.volume.shift().rolling(20).mean(), BODY=(q.close - q.open).abs() / a)); rows.append(g.merge(x, left_on='d', right_index=True))
G = pd.concat(rows).dropna(subset=['VOLR', 'BODY', 'ATRP', 'PEAK']); G['PA'] = G.PEAK / G.ATRP
G['pts'] = (G.ATRP > cuts['ATRP']).astype(int) + (G.VOLR > cuts['VOLR']).astype(int) + (G.BODY > cuts['BODY']).astype(int); G['grade'] = ['ABCD'[3 - p] for p in G.pts]
tr = G[G.yr.between(2019, 2021)]; te = G[G.yr >= 2022]; XS = [1, 2, 3, 5, 8, 13]
def terc(col): c = tr[col].quantile([1 / 3, 2 / 3]).values; return np.searchsorted(c, G[col].values, side='right')
G['t_ATRP'] = terc('ATRP'); G['t_VOLR'] = terc('VOLR'); G['t_BODY'] = terc('BODY'); G['t_AV'] = G.t_ATRP * 3 + G.t_VOLR; G['t_flat'] = 0; G['t_grade'] = G.pts
tr = G[G.yr.between(2019, 2021)]; te = G[G.yr >= 2022]
def surv(df, x): return (df.PA.values >= x).mean() if len(df) else np.nan
def brier(key):
    tot = 0
    for x in XS:
        p = {k: surv(tr[tr[key] == k], x) for k in tr[key].unique()}; pr = te[key].map(p).fillna(surv(tr, x)).values; tot += ((pr - (te.PA.values >= x)) ** 2).mean()
    return tot
base = brier('t_flat'); print(f'train {len(tr)} test {len(te)}\nBrier sum over x (test, lower better): FLAT {base:.4f}')
for k, nm in (('t_ATRP', 'ATRP tercile'), ('t_VOLR', 'flip-day volume tercile'), ('t_BODY', 'candle body tercile'), ('t_grade', 'price grade (tags)'), ('t_AV', 'ATRP x volume 3x3')): b = brier(k); print(f'  {nm:26} {b:.4f}  ({(b / base - 1) * 100:+.1f}% vs flat)')
print('\nP(peak >= x ATR) by group, TRAIN | TEST   (x = 1, 3, 8 ATR)   -> ordering must match')
for k, nm, lab in (('t_ATRP', 'ATRP', ['low', 'mid', 'high']), ('t_VOLR', 'volume at flip', ['low', 'mid', 'high']), ('t_BODY', 'candle body', ['low', 'mid', 'high']), ('t_grade', 'grade tags', ['0 (D)', '1 (C)', '2 (B)', '3 (A)'])):
    print(f' {nm}')
    for v in sorted(G[k].unique()):
        a, b = tr[tr[k] == v], te[te[k] == v]
        print(f'   {lab[v]:6} n {len(a):4d}|{len(b):4d}   ' + '   '.join(f'{x} ATR {surv(a, x) * 100:3.0f}|{surv(b, x) * 100:3.0f}%' for x in (1, 3, 8)) + f'   median PEAK {a.PEAK.median() * 100:4.1f}|{b.PEAK.median() * 100:4.1f}%')
