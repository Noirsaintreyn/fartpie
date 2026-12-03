"""Report 612 (Dec 3 2026, Rey: 'long only SPY has equal CAGR and half the DD, check if it is the same for QQQ'). DECLARED BEFORE RESULTS.
Claim to test: the daily vector, long only (hold when bull, cash when bear), matches buy-and-hold CAGR with about half the max drawdown, on SPY and on QQQ.
Data: Yahoo daily SPY (1993-) and QQQ (1999-), dividend-adjusted OHLC (auto_adjust). Rules (repo): daily_small.run_state_machine (NQ-tuned parameters, unchanged); decision at the close of day t-1 when reg[t-1]==1, filled at the open of day t, held open t -> open t+1; exit signal at a close fills the next open. Cash earns 0 (conservative; T-bill would add about 1-2%/yr in cash time, noted). Cost 0.02% per side (ETF spread+slippage) on every change. No stops, no leverage.
Read: CAGR, max drawdown (daily equity, open-to-open), Calmar (CAGR/maxDD), % time in market, flips, for strategy vs buy-and-hold, over the full history and by era: 2000-09 | 2010-17 | 2018 | 2019-21 (train) | 2022-23 | 2024-26 (test = all but train). Same for SPY and QQQ.
Bar for 'same thing': strategy CAGR >= 0.9 x buy-and-hold CAGR AND maxDD <= 0.6 x buy-and-hold maxDD, in the full history AND in the 2022-23 and 2024-26 eras (the regimes that were not used to tune anything about NQ). Because the state machine was built and tuned on NQ, any positive on SPY/QQQ is partly in-sample-adjacent: report it as such. Note: DD in a short era (2018, 2022-23) is a single episode; read it with that caveat.
"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS
import yfinance as yf
COST = .0002
def eqstats(r, nm):
    e = (1 + r).cumprod(); yrs = len(r) / 252; cagr = e.iloc[-1] ** (1 / yrs) - 1; dd = (e / e.cummax() - 1).min(); return cagr, dd
def run(tk, start):
    d = yf.download(tk, start=start, progress=False, auto_adjust=True); d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); d = d[['open', 'high', 'low', 'close', 'volume']].dropna()
    reg, lev, atr, _ = DS.run_state_machine(d.assign(datetime=d.index)); reg = pd.Series(np.asarray(reg), index=d.index)
    o = d.open; bh = (o.shift(-1) / o - 1)                                   # open t -> open t+1
    p = (reg.shift(1) == 1).astype(float)                                    # signal at close t-1, filled at open t
    chg = p.diff().abs().fillna(0); sr = p * bh - chg * COST; df = pd.DataFrame(dict(bh=bh, sr=sr, p=p)).dropna(); return df, int(chg.sum() / 2), d.index[0].date()
def eraof(y): return '2000-09' if y <= 2009 else '2010-17' if y <= 2017 else '2018' if y == 2018 else '2019-21' if y <= 2021 else '2022-23' if y <= 2023 else '2024-26'
res = {}
for tk, start in (('SPY', '1993-02-01'), ('QQQ', '1999-03-10')):
    df, nfl, first = run(tk, start); df['era'] = df.index.year.map(eraof); res[tk] = df
    print(f'\n===== {tk} from {first}: {len(df)} days, {nfl} round trips')
    def row(g, lab):
        cs, ds = eqstats(g.sr, 's'); cb, db = eqstats(g.bh, 'b'); inm = g.p.mean() * 100
        ok = (cs >= .9 * cb) and (abs(ds) <= .6 * abs(db))
        print(f'  {lab:<8} CAGR strat {cs*100:+6.2f}% vs BH {cb*100:+6.2f}% | maxDD {ds*100:6.1f}% vs {db*100:6.1f}% (ratio {abs(ds)/abs(db):.2f}) | Calmar {cs/abs(ds):5.2f} vs {cb/abs(db):5.2f} | in mkt {inm:3.0f}%  {"PASS" if ok else ""}')
    row(df, 'FULL')
    for e in ('2000-09', '2010-17', '2018', '2019-21', '2022-23', '2024-26'):
        g = df[df.era == e]
        if len(g) > 100: row(g, e)
    for y in range(max(df.index.year.min(), 2018), 2027):
        g = df[df.index.year == y]
        if len(g) > 100: cs, ds = eqstats(g.sr, ''); cb, db = eqstats(g.bh, ''); print(f'   {y}: strat {((1+g.sr).prod()-1)*100:+6.1f}% (DD {ds*100:5.1f}) vs BH {((1+g.bh).prod()-1)*100:+6.1f}% (DD {db*100:5.1f})  in mkt {g.p.mean()*100:3.0f}%')
