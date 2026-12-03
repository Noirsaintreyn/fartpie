"""Report 617 (Dec 3 2026, Rey: 'maybe 24h or regular or ovn' about the old SPY vector model). DECLARED BEFORE RESULTS.
Question: does the vector's long-only edge on SPY / QQQ live in the 24h hold, the regular session (RTH, open to close), or the overnight leg (close to next open)?
Legs per day t (dividend-adjusted OHLC): RTH_t = close_t/open_t - 1; ON_t = open_t+1/close_t - 1 (the night after day t); 24h_t = open_t+1/open_t - 1 = (1+RTH_t)(1+ON_t)-1.
Strictly causal vector gate: position in day t's legs = 1 if reg[t-1] == 1 (decision at the close of t-1, no look-ahead; this is the same timing as reports 612-612f). Variants: V24 = both legs while bull; VRTH = hold only the RTH leg while bull (flat overnight); VON = hold only the overnight leg while bull (flat in RTH). Cash earns the T-bill (^IRX) in the legs not held. Cost 0.02%/side applied on each entry/exit; VRTH and VON therefore trade every day and pay roughly 0.04%/day of cost; also shown gross of that daily churn cost.
Baselines: buy-and-hold 24h, hold-only-RTH (always), hold-only-overnight (always). Known anomaly motivating the test: most of the index drift accrues overnight. Hypothesis: the vector gate adds most on the leg where the drift is, so VON has the best Sharpe; VRTH adds little. 
Read: CAGR, Sharpe over T-bill, maxDD, by window FULL | 2018-26 | 2022-26; same split of eras as before (2000-09, 2010-17, 2018, 2019-21, 2022-23, 2024-26) for the Sharpe of each leg. Claim bar: a variant beats buy-and-hold 24h on Sharpe in 2018-26 AND 2022-26 AND the full history.
"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS, yfinance as yf
irx = yf.download('^IRX', start='1993-01-01', progress=False, auto_adjust=False)['Close']; irx = irx.iloc[:, 0] if hasattr(irx, 'columns') else irx; irx.index = pd.to_datetime(irx.index).tz_localize(None); RF = irx / 100 / 252
def st(r, rf):
    e = (1 + r).cumprod(); y = len(r) / 252; ex = r - rf; return (e.iloc[-1] ** (1 / y) - 1) * 100, (e / e.cummax() - 1).min() * 100, ex.mean() / ex.std() * np.sqrt(252)
def eraof(y): return '2000-09' if y <= 2009 else '2010-17' if y <= 2017 else '2018' if y == 2018 else '2019-21' if y <= 2021 else '2022-23' if y <= 2023 else '2024-26'
for tk, h in (('SPY', '1993-02-01'), ('QQQ', '1999-03-10')):
    d = yf.download(tk, start=h, progress=False, auto_adjust=True); d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); d = d[['open', 'high', 'low', 'close', 'volume']].dropna()
    reg, _, _, _ = DS.run_state_machine(d.assign(datetime=d.index)); reg = pd.Series(np.asarray(reg), index=d.index); g = (reg.shift(1) == 1).astype(float)
    f = pd.DataFrame(dict(rth=d.close / d.open - 1, on=d.open.shift(-1) / d.close - 1, g=g)); f['rf'] = RF.reindex(f.index).ffill().fillna(0); f = f.dropna(); rfl = f.rf * 0.0
    f['bh24'] = (1 + f.rth) * (1 + f.on) - 1; f['bhR'] = f.rth; f['bhO'] = f.on; chg = f.g.diff().abs().fillna(0); c1 = chg * .0002 * 1.0   # each flip of the gate is a round trip leg change (2 sides handled by the diff sums)
    f['V24'] = f.g * f.bh24 + (1 - f.g) * f.rf - c1                                   # hold both legs when bull; hold ~overnight gap too
    f['VRTH_g'] = f.g * f.rth + (1 - f.g) * f.rf; f['VRTH'] = f.VRTH_g - f.g * .0004   # in RTH only on bull days: two sides every bull day
    f['VON_g'] = f.g * f.on + (1 - f.g) * f.rf; f['VON'] = f.VON_g - f.g * .0004
    print(f'\n{tk}: CAGR | maxDD | Sharpe over T-bill  (windows FULL | 2018-26 | 2022-26)')
    for lab, col in (('BH 24h', 'bh24'), ('BH RTH only', 'bhR'), ('BH overnight only', 'bhO'), ('VECTOR 24h', 'V24'), ('VECTOR RTH only (net)', 'VRTH'), ('VECTOR RTH only (gross)', 'VRTH_g'), ('VECTOR overnight only (net)', 'VON'), ('VECTOR overnight only (gross)', 'VON_g')):
        s = []
        for a in ('1900', '2018', '2022'):
            gg = f[f.index.year >= int(a)]; x = st(gg[col], gg.rf); s.append(f'{x[0]:+6.2f}% {x[1]:6.1f}% {x[2]:5.2f}')
        print(f'  {lab:<30} ' + ' | '.join(s))
    print('  Sharpe by era (BH24 | V24 | VRTH net | VON net | BH RTH | BH ON):')
    for e in ('2000-09', '2010-17', '2018', '2019-21', '2022-23', '2024-26'):
        gg = f[f.index.year.map(eraof) == e]
        if len(gg) > 150: print(f'    {e:<8} ' + '  '.join(f'{st(gg[c], gg.rf)[2]:+5.2f}' for c in ('bh24', 'V24', 'VRTH', 'VON', 'bhR', 'bhO')))
