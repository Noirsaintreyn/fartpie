"""Nov 30 2026 (Rey: did we test adding a breakout strategy to the vector; test all of it): BREAKOUT AS ITS OWN LEG and AS A FLIP FILTER on the sub-$5 daily universe (1,656 names, wide_daily_ohlcv; bar eligible if close < $5 and 20d median dollar volume >= $500k, the live bot's MIN_DV).
Events (point in time, fire on the close of day t, enter t+1 open): B20/B50/B250 = close above the prior 20/50/250-session high WITH volume >= 2x the 20d median (volume-confirmed = primary); unconfirmed variants descriptive.
Exits are signals, no time holds: E10 = first close below the prior 10-session low (exit next open); EV = first close with the daily vector no longer bull (exit next open; only events that fire while the vector is bull). Net of 40bp round trip (as report 400).
Declared primary (5 tests, Bonferroni alpha .01): (1) B20v, (2) B50v, (3) B250v vs the all-eligible-bars baseline with the same exit E10; (4) B20v while the vector is bull vs B20v while not bull (EV vs E10 not comparable, so both use E10); (5) vector bull FLIPS (EV exit) with a breakout confirmed in the prior 5 sessions (brk20_5d or brk50_5d, volume-confirmed) vs flips without, i.e. 'breakout added to the vector as a filter'.
Statistic: event minus baseline mean net return (5/95 winsorized, since sub-$5 tails are huge), date-clustered OLS t; also median and share >= +50% path peak not available here so share of trades net > +20%. Eras: 2018 | 2019-21 (train) | 2022-23 | 2024-26; test = 2018 + 2022+. Admit only |t|>=2.6 in test, same sign train, same sign in 2022-23 and 2024-26."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
sys.path.insert(0, 'xs'); from vector_pine import run_state_machine; from brk_feats import feats
S = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'; COST = 0.004
W = pickle.load(open(S + 'ext/wide_daily_ohlcv.pkl', 'rb')); rows = []
for tk, q0 in W.items():
    q = q0[['open', 'high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]
    if len(q) < 300: continue
    reg, lev, atr, _ = run_state_machine(q.assign(datetime=q.index)); F = feats(q); n = len(q); o = q.open.values; c = q.close.values; l = q.low.values; v = q.volume.values
    dv20 = pd.Series(c * v, index=q.index).rolling(20).median().values; low10 = pd.Series(l, index=q.index).shift(1).rolling(10).min().values
    s10 = np.flatnonzero(c < low10); sv = np.flatnonzero(reg != 1); bull = reg == 1; flip = bull & np.r_[False, reg[:-1] != 1]
    ok = (c < 5) & (dv20 >= 5e5) & (np.arange(n) >= 260) & (np.arange(n) < n - 2)
    ev = {k: (F[k].values > 0) & (F.dvol_x.values >= 2) for k in ('brk20', 'brk50', 'brk250')}
    ev_u = {k + 'u': F[k].values > 0 for k in ('brk20', 'brk50', 'brk250')}; c5 = ((F.brk20_5d.values > 0) | (F.brk50_5d.values > 0)) & (F.bvol20.values >= 2) | (F.bvol50.values >= 2)
    for t in np.flatnonzero(ok):
        i = np.searchsorted(s10, t + 1); e10 = s10[i] + 1 if i < len(s10) and s10[i] + 1 < n else np.nan
        r10 = o[int(e10)] / o[t + 1] - 1 - COST if e10 == e10 else np.nan
        rv = np.nan
        if bull[t]:
            j = np.searchsorted(sv, t + 1)
            if j < len(sv) and sv[j] + 1 < n: rv = o[sv[j] + 1] / o[t + 1] - 1 - COST
        rows.append((tk, q.index[t], r10, rv, bool(bull[t]), bool(flip[t]), bool(c5[t]), *[bool(ev[k][t]) for k in ('brk20', 'brk50', 'brk250')], *[bool(ev_u[k][t]) for k in ('brk20u', 'brk50u', 'brk250u')]))
D = pd.DataFrame(rows, columns=['tk', 'd', 'r10', 'rv', 'bull', 'flip', 'c5', 'B20v', 'B50v', 'B250v', 'B20u', 'B50u', 'B250u']); D['yr'] = D.d.dt.year
D['era'] = np.select([D.yr <= 2018, D.yr <= 2021, D.yr <= 2023], ['2018', '2019-21', '2022-23'], '2024-26'); D.to_pickle(S + 'brk_leg.pkl')
print(f'eligible bars {len(D)}; names {D.tk.nunique()}; B20v {D.B20v.sum()}, B50v {D.B50v.sum()}, B250v {D.B250v.sum()}, bull-flip bars {D.flip.sum()}')
def win(s): lo, hi = s.quantile([.05, .95]); return s.clip(lo, hi)
def cmp(base, ev, y, nm):
    out = f'{nm:<34}'
    for per, sel in (('train 2019-21', D.era == '2019-21'), ('test', D.era.isin(['2018', '2022-23', '2024-26'])), ('2018', D.era == '2018'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
        b = base & sel & D[y].notna(); e = ev & sel & D[y].notna()
        if e.sum() < 20: out += f'| {per}: n={e.sum()} '; continue
        g = D[b | e]; yy = win(g[y]); X = sm.add_constant(e[b | e].astype(float)); f = sm.OLS(yy, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g.d)[0]})
        out += f'| {per}: n{int(e.sum()):5d} ev {yy[e[b | e]].mean() * 100:+6.2f}% base {yy[~e[b | e]].mean() * 100:+6.2f}% d {f.params.iloc[1] * 100:+6.2f} t{f.tvalues.iloc[1]:+5.1f} med {g[y][e[b | e]].median() * 100:+5.1f}% '
    print(out)
allb = D.r10.notna()
print('\n== (1)-(3) volume-confirmed breakouts vs all eligible bars, exit E10 (net 40bp, winsorized mean; d = event minus baseline, pp)')
for k in ('B20v', 'B50v', 'B250v'): cmp(allb & ~D[k], D[k], 'r10', k)
print('\n   descriptive: unconfirmed breakouts');
for k in ('B20u', 'B50u', 'B250u'): cmp(allb & ~D[k], D[k], 'r10', k)
print('\n== (4) B20v while the vector is bull vs B20v while not bull (E10 exit)')
ev = D.B20v & D.bull; ba = D.B20v & ~D.bull; cmp(ba, ev, 'r10', 'B20v bull vs not-bull'); print('   B50v:'); cmp(D.B50v & ~D.bull, D.B50v & D.bull, 'r10', 'B50v bull vs not-bull')
print('\n   references: bull state alone vs not bull (E10), vector flip bars alone vs all bars (E10)'); cmp(allb & ~D.bull, D.bull, 'r10', 'bull state'); cmp(allb & ~D.flip, D.flip, 'r10', 'vector bull flip')
print('\n== (5) vector bull flips (EV exit = vector exit) with breakout confirmed in the prior 5 sessions vs without')
fl = D.flip & D.rv.notna(); cmp(fl & ~D.c5, fl & D.c5, 'rv', 'flip + breakout(5d) vs flip alone');
print('   same flips, exit E10:'); fl2 = D.flip & D.r10.notna(); cmp(fl2 & ~D.c5, fl2 & D.c5, 'r10', 'flip + breakout(5d) vs flip alone (E10)')
print('\n== reference: raw level of vector flip trades (EV exit), net 40bp');
for per, sel in (('2018', D.era == '2018'), ('2019-21', D.era == '2019-21'), ('2022-23', D.era == '2022-23'), ('2024-26', D.era == '2024-26')):
    g = D[fl & sel]; print(f'   {per}: n={len(g)} mean win {win(g.rv).mean() * 100:+.2f}% median {g.rv.median() * 100:+.2f}% share>+20% {(g.rv > .2).mean():.1%}')
