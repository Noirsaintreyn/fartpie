"""Report 609 (Dec 2 2026, Rey: 'try 4h' after weekly/monthly (608) did not beat daily). DECLARED BEFORE RESULTS.
607 already gave 4h flips by grade (n 676, net +9.5%) but not against a daily control on the SAME names and window. Here: the 317-name lowpx_1h_3y universe, Dec 2023 - Nov 2026 (the only intraday history; no 2019-21, so no train/test split, read by year 2024 | 2025 | 2026), same gate, same entry/exit rules as 607/608 (flip at bar close, entry next open, vector-only exit next open, 1% round trip), timeframes: 1h, 4h, 1D (daily bars built from the 1h RTH bars, 5-6 bar/day 4h as the bot builds it).
Hypothesis (Rey's frame): 4h sits between the speed of daily and the staying power of weekly; if it beats daily per trade AND per year (same sign each year) it is a candidate. Mechanism for failure: 4h bars include the open/close gap noise and a partial 13:30-16:00 bar; more flips (more whipsaw) at 1% cost.
Bar: 4h net mean > daily net mean in every year 2024 | 2025 | 2026 and pooled cluster t of the difference >= 2. Also report trades/yr, capture (gross/peak), hold, and total net return summed per year per name-slot (net mean x trades) so activity differences are visible.
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings, json; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS
CUT = json.load(open(WT + '/flip_card_cuts.json'))['ATRP']; COST = .01
P = pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/lowpx_1h_3y.pkl', 'rb')); AG = dict(open='first', high='max', low='min', close='last', volume='sum')
rows = []
for tk, raw in P.items():
    x = raw.copy(); x.columns = [c.lower() for c in x.columns]; x.index = pd.to_datetime(x.index).tz_localize(None); x = x[~x.index.duplicated()].sort_index().dropna(subset=['close'])
    if len(x) < 500: continue
    Dd = x.resample('1D').agg(AG).dropna(subset=['close'])
    if len(Dd) < 160: continue
    rd, ld, ad, _ = DS.run_state_machine(Dd.assign(datetime=Dd.index)); dd = pd.DataFrame(dict(atrp=ad / Dd.close.values, dv=(Dd.close * Dd.volume).rolling(20).median().values, px=Dd.close.values), index=Dd.index).shift(1)
    for tf, B in (('1h', x[['open', 'high', 'low', 'close', 'volume']]), ('4h', x.resample('4h', origin='start_day', offset='9h30min', label='left', closed='left').agg(AG).dropna(subset=['close'])), ('1D', Dd)):
        if len(B) < 120: continue
        reg, lev, atr, _ = DS.run_state_machine(B.assign(datetime=B.index)); reg = np.asarray(reg); n = len(B); O = B.open.values; H = B.high.values; ix = B.index; i = 60 if tf != '1D' else 30
        while i < n - 2:
            if reg[i] == 1 and reg[i - 1] != 1:
                j = i + 1
                while j < n - 1 and reg[j] == 1: j += 1
                closed = j < n - 1 and reg[j] != 1
                if closed:
                    g = dd.loc[:ix[i].normalize()]; g = g.iloc[-1] if len(g) else None
                    if g is not None and g.px < 5 and g.dv >= 5e5 and g.atrp >= CUT:
                        en = O[i + 1]; ex = O[j + 1]; rows.append(dict(tk=tk, tf=tf, t=ix[i], day=ix[i].normalize(), gross=ex / en - 1, peak=H[i + 1:j + 1].max() / en - 1, hold=(ix[j + 1] - ix[i + 1]).days))
                i = j if closed else n
            else: i += 1
T = pd.DataFrame(rows); T['net'] = T.gross - COST; T['yr'] = T.t.dt.year
def ct(g): return sm.OLS(g.net.values, np.ones(len(g))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.day)[0]}).tvalues[0] if len(g) > 8 else np.nan
print('trades', T.groupby('tf').size().to_dict())
for tf in ('1h', '4h', '1D'):
    S = T[T.tf == tf]; print(f'\n== {tf}: n {len(S)} ({len(S)/2.9:.0f}/yr) net {S.net.mean()*100:+.2f}% (t {ct(S):+.1f}) gross {S.gross.mean()*100:+.2f}% med {S.net.median()*100:+.2f}% win {(S.net>0).mean()*100:.0f}% peak {S.peak.mean()*100:.1f}% capture {S.gross.mean()/S.peak.mean()*100:.0f}% hold {S.hold.mean():.0f}d')
    print('   by year: ' + '  '.join(f'{y}: n {len(S[S.yr==y]):3d} net {S[S.yr==y].net.mean()*100:+6.2f}% med {S[S.yr==y].net.median()*100:+6.2f}% sumNet {S[S.yr==y].net.sum()*100:+7.0f}%' for y in (2024, 2025, 2026)))
for a, b in (('4h', '1D'), ('1h', '1D')):
    A = T[T.tf == a]; B = T[T.tf == b]; print(f'\n{a} minus {b} per-trade net by year: ' + '  '.join(f'{y}: {(A[A.yr==y].net.mean()-B[B.yr==y].net.mean())*100:+.2f}pp' for y in (2024, 2025, 2026)))
    S = pd.concat([A.assign(on=1.0), B.assign(on=0.0)]); f = sm.OLS(S.net, sm.add_constant(S.on)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(S.day)[0]}); print(f'   pooled difference {f.params.iloc[1]*100:+.2f}pp cluster t {f.tvalues.iloc[1]:+.2f}')
