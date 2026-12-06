"""Report 640 (Dec 5 2026, Rey: 'risk adjust daily with spy'). DECLARED BEFORE RESULTS.
Takes the 639 SPY variants (A 4h/4h, B 4h entry daily exit, C daily-bull-gated 4h entry daily exit, D daily/daily) and puts them on a proper daily return series (entry day = close/entry price - 1 - 3bp, held days close-to-close, exit day = exit price/prior close - 1, flat = 0%, rf = 0 so Sharpe is conservative for a flat-cash strategy). Compare with buy and hold SPY over the same dates: ann. return (CAGR), annualised vol, Sharpe, Sortino, max drawdown, Calmar, exposure, beta and alpha (annualised, Newey-lag-5 t) from daily regression on SPY, Sharpe by era (18 | 19-21 | 22-23 | 24-26). Then 'matched risk': each strategy scaled (leverage factor) to SPY's volatility and, separately, to SPY's max drawdown, reporting resulting CAGR (an unlevered strategy that earns less raw return but with ~half the risk is only better if the scaled CAGR beats SPY; leverage ignores borrowing cost, so treat as an upper bound). Extra declared variant D-VT = D with position size clip(10% target vol / 20d realised vol, 0, 1.5) on held days (not tuned).
Hypothesis: A is worse than SPY on risk-adjusted terms; B/C/D are about equal in return per unit of exposure and better on drawdown, but with 8-49 trades the Sharpe gap to SPY is not statistically distinguishable."""
import os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('xs/report_639_spy_4h_entry_daily_exit.py').read(); exec(src.split("V = {v: simulate(v)[0]")[0])
V = {v: simulate(v)[0] for v in ('A', 'B', 'C', 'D')}
spy_r = spy_c.pct_change().fillna(0.0); dates = spy_c.index; px4 = b4.open; opn = spy_o
def daily_series(trades, variant):
    r = pd.Series(0.0, index=dates); held = pd.Series(0.0, index=dates)
    for en, ex, ret, _ in trades:
        e_d, x_d = en.normalize(), ex.normalize(); ep = px4.get(en) if variant != 'D' else opn.get(e_d); xp = px4.get(ex) if variant != 'D' else opn.get(x_d)
        if ep is None or xp is None or np.isnan(ep) or np.isnan(xp): continue
        span = dates[(dates >= e_d) & (dates <= x_d)]
        for k, dt in enumerate(span):
            prev = spy_c.shift(1).get(dt)
            if len(span) == 1: v = xp / ep - 1 - COST
            elif k == 0: v = spy_c[dt] / ep - 1 - COST
            elif k == len(span) - 1: v = xp / prev - 1
            else: v = spy_c[dt] / prev - 1
            r[dt] = v; held[dt] = 1.0
    return r, held
def stats(r, lab, held=None):
    n = len(r); yrs = n / 252; eq = (1 + r).cumprod(); cg = eq.iloc[-1] ** (1 / yrs) - 1; vol = r.std() * np.sqrt(252); dn = r[r < 0].std() * np.sqrt(252); mdd = (eq / eq.cummax() - 1).min()
    X = np.c_[np.ones(n), spy_r.reindex(r.index).values]; b = np.linalg.lstsq(X, r.values, rcond=None)[0]; res = r.values - X @ b
    # Newey-West (lag 5) se for alpha
    L = 5; u = X * res[:, None]; S = u.T @ u / n
    for l in range(1, L + 1): w = 1 - l / (L + 1); G = u[l:].T @ u[:-l] / n; S += w * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X / n); cov = XtXi @ S @ XtXi / n; ta = b[0] / np.sqrt(cov[0, 0])
    return dict(lab=lab, cagr=cg * 100, vol=vol * 100, sharpe=r.mean() * 252 / vol if vol > 0 else np.nan, sortino=r.mean() * 252 / dn if dn > 0 else np.nan, mdd=mdd * 100, calmar=cg / abs(mdd) if mdd < 0 else np.nan, expo=(held.mean() * 100 if held is not None else 100), beta=b[1], alpha=b[0] * 252 * 100, talpha=ta)
D_ = {}; H_ = {}
for v in ('A', 'B', 'C', 'D'): D_[v], H_[v] = daily_series(V[v], v)
# D-VT
rv = spy_r.rolling(20).std().shift(1) * np.sqrt(252); sz = (0.10 / rv).clip(0, 1.5).fillna(1.0); D_['D-VT'] = D_['D'] * sz.where(H_['D'] > 0, 1.0); H_['D-VT'] = H_['D']
D_['SPY'] = spy_r.copy(); H_['SPY'] = pd.Series(1.0, index=dates)
first = min(V[v][0][0] for v in V if V[v]).normalize(); rows = []
for k in ('A', 'B', 'C', 'D', 'D-VT', 'SPY'):
    rr = D_[k][dates >= first]; rows.append(stats(rr, k, H_[k][dates >= first]))
T = pd.DataFrame(rows).set_index('lab'); print(f'window {first.date()} -> {dates[-1].date()} ({(dates >= first).sum()} sessions)'); print(T.round(2).to_string())
print('\nSharpe by era (rf 0):'); E = lambda a, b: (dates >= a) & (dates <= b)
for k in ('A', 'B', 'C', 'D', 'D-VT', 'SPY'):
    print(f'  {k:5s} ' + ' | '.join(f'{lab} {D_[k][E(a, b)].mean() * 252 / (D_[k][E(a, b)].std() * np.sqrt(252) + 1e-12):+.2f}' for lab, a, b in (('18', '2018-01-01', '2018-12-31'), ('19-21', '2019-01-01', '2021-12-31'), ('22-23', '2022-01-01', '2023-12-31'), ('24-26', '2024-01-01', '2026-12-31'))))
print('\nMATCHED RISK (scale factor k applied to daily strategy returns; k*r, no financing cost) vs SPY CAGR %.1f%%, vol %.1f%%, maxDD %.1f%%:' % (T.loc['SPY', 'cagr'], T.loc['SPY', 'vol'], T.loc['SPY', 'mdd']))
for k in ('A', 'B', 'C', 'D', 'D-VT'):
    rr = D_[k][dates >= first]; kv = T.loc['SPY', 'vol'] / T.loc[k, 'vol']; eqv = (1 + kv * rr).cumprod(); cv = eqv.iloc[-1] ** (252 / len(rr)) - 1
    ks = np.linspace(.2, 6, 291); best = None
    for kk in ks:
        e = (1 + kk * rr).cumprod(); dd = (e / e.cummax() - 1).min()
        if dd * 100 >= T.loc['SPY', 'mdd']: best = (kk, e.iloc[-1] ** (252 / len(rr)) - 1)
    print(f'  {k:5s} vol-matched k={kv:.2f}: CAGR {cv*100:+.1f}%, maxDD {((eqv/eqv.cummax()-1).min())*100:.1f}% | DD-matched k={best[0]:.2f}: CAGR {best[1]*100:+.1f}%' if best else f'  {k} vol-matched k={kv:.2f}: CAGR {cv*100:+.1f}%')
