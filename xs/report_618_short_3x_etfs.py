"""Report 618 (Dec 3 2026, Rey: 'I heard quants usually short 3x leveraged ETFs, wanna test the 4h or 1h shorts or daily'). DECLARED BEFORE RESULTS.
Why quants do it: a daily-reset 3x ETF loses to volatility drag (beta slippage), so a short earns the decay when the underlying chops; the pair trade (short a 3x bull and its 3x bear together, e.g. TQQQ + SQQQ) harvests the decay with the index direction netted out. The cost is borrow (hard-to-borrow fees on 3x products), squeezes in trending markets, and the short's unlimited-loss geometry.
Tests (all on ETF prices, dividends adjusted, fixed-notional short return = -(next open / open - 1) per day, i.e. daily-rebalanced notional, which is how a margin account would hold it):
 S0 static single short: always short ETF X (TQQQ, UPRO, SOXL, and the bears SQQQ, SPXU, SOXS).
 S2 pair short: short bull and bear of the same index, 50/50 notional, rebalanced daily (TQQQ+SQQQ, UPRO+SPXU, SOXL+SOXS).
 S1 vector-gated short: the repo vector (NQ-tuned, unchanged) run on the ETF's own bars; short only while the ETF's own vector is BEAR (decision at close of t-1, fill open t), cash at T-bill otherwise. Timeframes: daily (2010-2026) and 4h / 1h (yfinance intraday, only about the last 730 days, so a short window).
Costs declared: borrow 3% a year on notional short (6% sensitivity), 0.03% per side on entries/exits of the gated versions, T-bill (^IRX) interest on cash in the gated versions, none on the static short's collateral (conservative; a real short earns rebate on proceeds).
Hypotheses (declared): (1) S0 on a 3x bull earns decay on paper but with a very deep drawdown from squeezes; (2) S2 pair short earns the decay with a much smaller drawdown; (3) S1 gating improves Sharpe over S0 by shorting only in down-trends (own vector bear) and avoiding bull squeezes. Not the question here but noted: shorting the 3x BEAR products (SQQQ etc.) in a bear trend is the dangerous squeeze case.
Read: CAGR, maxDD, Sharpe by era 2010-18 | 2019-21 (train) | 2022-23 | 2024-26 (test: all but train). Claim bar: S1 or S2 positive Sharpe in train and every test era, test max drawdown under 50%, still positive at 6% borrow.
"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS, yfinance as yf
irx = yf.download('^IRX', start='2009-01-01', progress=False, auto_adjust=False)['Close']; irx = irx.iloc[:, 0] if hasattr(irx, 'columns') else irx; irx.index = pd.to_datetime(irx.index).tz_localize(None); RF = irx / 100 / 252
def clean(d):
    d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); return d[['open', 'high', 'low', 'close', 'volume']].dropna()
def eraof(y): return '2010-18' if y <= 2018 else '2019-21' if y <= 2021 else '2022-23' if y <= 2023 else '2024-26'
def stats(r, rf=None):
    r = r.dropna(); e = (1 + r).cumprod(); y = len(r) / 252; cg = (e.iloc[-1] ** (1 / y) - 1) * 100 if e.iloc[-1] > 0 else -100; dd = (e / e.cummax() - 1).min() * 100; ex = r - (rf if rf is not None else 0); return cg, dd, ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan
PAIRS = (('TQQQ', 'SQQQ'), ('UPRO', 'SPXU'), ('SOXL', 'SOXS')); D = {}
for a, b in PAIRS:
    for t in (a, b): D[t] = clean(yf.download(t, start='2009-06-01', progress=False, auto_adjust=True))
def short_ret(d): return -(d.open.shift(-1) / d.open - 1)
def gated(d, borrow, cost=.0003):
    reg, _, _, _ = DS.run_state_machine(d.assign(datetime=d.index)); g = (pd.Series(np.asarray(reg), index=d.index).shift(1) == -1).astype(float); sr = short_ret(d); rf = RF.reindex(d.index).ffill().fillna(0)
    chg = g.diff().abs().fillna(0); return (g * (sr - borrow / 252) + (1 - g) * rf - chg * cost).dropna(), g
def block(name, f, rf):
    rf = rf.reindex(f.index).fillna(0)
    print(f'  {name:<26} ' + ' | '.join(f'{lab} {s[0]:+7.1f}% dd {s[1]:6.1f}% sh {s[2]:5.2f}' for lab, s in ((e, stats(f[f.index.year.map(eraof) == e], rf[f.index.year.map(eraof) == e])) for e in ('2010-18', '2019-21', '2022-23', '2024-26'))) + f' || ALL {stats(f, rf)[0]:+7.1f}% dd {stats(f, rf)[1]:6.1f}% sh {stats(f, rf)[2]:5.2f}')
for borrow in (.03, .06):
    print(f'\n######## DAILY 2010-2026, borrow {borrow*100:.0f}% a year ########')
    for a, b in PAIRS:
        da, db = D[a], D[b]; rf = RF.reindex(da.index).ffill().fillna(0); print(f'\n{a} / {b}')
        for t in (a, b): block(f'S0 static short {t}', (short_ret(D[t]) - borrow / 252).dropna(), rf.reindex(D[t].index).ffill().fillna(0))
        j = da.index.intersection(db.index); pr = (0.5 * short_ret(da).reindex(j) + 0.5 * short_ret(db).reindex(j) - borrow / 252).dropna(); block(f'S2 pair short {a}+{b}', pr, rf.reindex(pr.index).fillna(0))
        for t in (a, b):
            g, p = gated(D[t], borrow); block(f'S1 vector short {t} (D)', g, rf.reindex(g.index).fillna(0)); print(f'      {t}: time short {p.mean()*100:.0f}%')
# intraday windows
print('\n######## INTRADAY (yfinance 1h, last ~730 days) vector-gated short, borrow 3% ########')
for t in ('TQQQ', 'SQQQ', 'UPRO', 'SPXU', 'SOXL', 'SOXS'):
    try: x = clean(yf.download(t, period='729d', interval='1h', progress=False, auto_adjust=True))
    except Exception as e: print(t, 'no 1h', str(e)[:60]); continue
    x = x[(x.index.hour * 60 + x.index.minute >= 570) & (x.index.hour * 60 + x.index.minute < 960)] if x.index.tz is None else x
    for tf, rule in (('1h', None), ('4h', '4h')):
        q = x if rule is None else x.resample(rule, origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', volume='sum')).dropna(subset=['close'])
        if len(q) < 200: continue
        reg, _, _, _ = DS.run_state_machine(q.assign(datetime=q.index)); g = (pd.Series(np.asarray(reg), index=q.index).shift(1) == -1).astype(float); sr = -(q.open.shift(-1) / q.open - 1); bars_per_day = 7 if rule is None else 2
        net = (g * (sr - .03 / 252 / bars_per_day) - g.diff().abs().fillna(0) * .0003).dropna(); st0 = (sr - .03 / 252 / bars_per_day).dropna()
        d = lambda s: s.groupby(s.index.normalize()).apply(lambda r: (1 + r).prod() - 1)
        a_, b_ = stats(d(net)), stats(d(st0)); print(f'  {t:<5} {tf}: vector short CAGR {a_[0]:+7.1f}% dd {a_[1]:6.1f}% sh {a_[2]:5.2f} (short {g.mean()*100:.0f}% of bars, {int(g.diff().abs().sum()/2)} round trips) | static short CAGR {b_[0]:+7.1f}% dd {b_[1]:6.1f}% sh {b_[2]:5.2f}  over {len(d(net))} days')
