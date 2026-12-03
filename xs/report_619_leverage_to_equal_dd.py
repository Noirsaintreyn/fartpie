"""Report 619 (Dec 3 2026, Rey: 'if we leveraged to equal DD would any model be positive'). DECLARED BEFORE RESULTS.
Question: scale each vector variant with leverage L so its maximum drawdown equals buy-and-hold's maxDD IN THE SAME WINDOW; is its CAGR then above buy-and-hold's (i.e. a positive risk-matched edge)?
Variants (SPY and QQQ, dividend-adjusted, causal gate reg[t-1]==1, T-bill when out, as 617c): V24 (24h hold while bull, 0.02%/side), VON (overnight only while bull) at 0, 0.5 and 1.0 bp per side. Trading costs are inside the unlevered daily return, so they scale with L.
Leverage mechanics: levered daily return = L x (r_s - rf) + rf - (L-1) x spread/252, i.e. the extra (L-1) is borrowed at T-bill + 0.50% a year (declared; margin loans for a retail account are higher, futures/swap financing about T-bill + 0.3-0.5%); constant daily-rebalanced leverage. L is found by bisection on [0.5, 12] so that the levered maxDD equals buy-and-hold's maxDD in the window. Windows: FULL (SPY 1993-, QQQ 1999-), 2018-26, 2022-26. Also report with spread 1.5% (retail margin) as sensitivity.
Hypothesis (Rey's): the overnight model with its low vol, once levered to the buy-and-hold drawdown, earns more CAGR than buy-and-hold in every window; V24 does not. Caveat declared: max drawdown is a single episode so matching it is an in-sample risk match; a leveraged overnight position faces gap risk (the whole return is the gap) and margin calls in a crash that the daily-return arithmetic here does not capture.
Bar: levered CAGR > buy-and-hold CAGR in FULL, 2018-26 and 2022-26 at 0.5 bp and 0.5% spread.
"""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS, yfinance as yf
irx = yf.download('^IRX', start='1993-01-01', progress=False, auto_adjust=False)['Close']; irx = irx.iloc[:, 0] if hasattr(irx, 'columns') else irx; irx.index = pd.to_datetime(irx.index).tz_localize(None); RF = irx / 100 / 252
def cg(r): e = (1 + r).cumprod(); return (e.iloc[-1] ** (252 / len(r)) - 1) * 100 if e.iloc[-1] > 0 else -100
def dd(r): e = (1 + r).cumprod(); return (e / e.cummax() - 1).min() * 100
def sh(r, rf): ex = r - rf; return ex.mean() / ex.std() * np.sqrt(252)
def lev(r, rf, L, sp): return L * (r - rf) + rf - (L - 1) * sp / 252
def solve(r, rf, target, sp):
    lo, hi = 0.3, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if dd(lev(r, rf, mid, sp)) < target: hi = mid
        else: lo = mid
    return (lo + hi) / 2
for tk, h in (('SPY', '1993-02-01'), ('QQQ', '1999-03-10')):
    d = yf.download(tk, start=h, progress=False, auto_adjust=True); d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); d = d[['open', 'high', 'low', 'close', 'volume']].dropna()
    reg, _, _, _ = DS.run_state_machine(d.assign(datetime=d.index)); g = (pd.Series(np.asarray(reg), index=d.index).shift(1) == 1).astype(float)
    f = pd.DataFrame(dict(rth=d.close / d.open - 1, on=d.open.shift(-1) / d.close - 1, g=g)); f['rf'] = RF.reindex(f.index).ffill().fillna(0); f = f.dropna(); f['bh'] = (1 + f.rth) * (1 + f.on) - 1; chg = f.g.diff().abs().fillna(0)
    V = {'V24 + T-bill': f.g * f.bh + (1 - f.g) * f.rf - chg * .0002}
    for c in (0, .00005, .0001): V[f'VON + T-bill ({c*1e4:.1f} bp)'] = f.g * f.on + (1 - f.g) * f.rf - f.g * 2 * c
    for sp in (.005, .015):
        print(f'\n{tk}: levered to buy-and-hold maxDD, financing T-bill + {sp*100:.1f}%  (L = leverage, CAGR vs BH, Sharpe over T-bill)')
        for lab, a in (('FULL', '1900'), ('2018-26', '2018'), ('2022-26', '2022')):
            m = f.index.year >= int(a); bh = f.bh[m]; rf = f.rf[m]; tgt = dd(bh)
            print(f'  {lab:<8} BH: CAGR {cg(bh):6.2f}% maxDD {tgt:6.1f}% Sharpe {sh(bh, rf):.2f}')
            for k, v in V.items():
                r = v[m]; L = solve(r, rf, tgt, sp); rl = lev(r, rf, L, sp); gap = cg(rl) - cg(bh)
                print(f'     {k:<24} L {L:5.2f}x  CAGR {cg(rl):6.2f}% ({gap:+6.2f}pp vs BH)  maxDD {dd(rl):6.1f}%  Sharpe {sh(rl, rf):.2f}  unlevered {cg(r):5.2f}% / {dd(r):5.1f}%')
