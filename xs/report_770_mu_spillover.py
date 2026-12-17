"""770: MU earnings spillover to ORCL / TSLA (declared in IDEOLOGY.md before results)."""
import numpy as np, pandas as pd, yfinance as yf, warnings
warnings.filterwarnings('ignore')
T = ['MU', 'ORCL', 'TSLA', 'NVDA', 'SMH', 'QQQ']
X = yf.download(T, start='2015-01-01', end='2026-12-17', progress=False, auto_adjust=True)['Close']; X.index = pd.DatetimeIndex(X.index).tz_localize(None).normalize()
R = X.pct_change()
E = yf.Ticker('MU').get_earnings_dates(limit=60); E.index = pd.DatetimeIndex(E.index).tz_convert('America/New_York').tz_localize(None)
ev = sorted({d for d in E.index if d < pd.Timestamp('2026-12-17') and d > pd.Timestamp('2016-01-01')})
rows = []
for d in ev:
    k = X.index.searchsorted(d.normalize(), side='right') if d.hour >= 12 else X.index.searchsorted(d.normalize())   # after the close -> next session
    if k >= len(X) or k < 260: continue
    day = X.index[k]; row = dict(event=d, day=day)
    for t in T[:-1]:
        b = R[t].iloc[k - 252:k].cov(R.QQQ.iloc[k - 252:k]) / R.QQQ.iloc[k - 252:k].var()
        row[t] = R[t].iloc[k]; row[t + '_adj'] = R[t].iloc[k] - b * R.QQQ.iloc[k]
    row['QQQ'] = R.QQQ.iloc[k]; rows.append(row)
D = pd.DataFrame(rows).dropna(subset=['MU']); print(f"770: {len(D)} MU earnings reactions {D.day.min():%Y-%m} -> {D.day.max():%Y-%m}\n")
evd = set(D.day)
def line(t):
    x, y = D['MU_adj'], D[t + '_adj']; c = x.corr(y); sl = np.polyfit(x, y, 1)[0]
    up, dn = D[D.MU_adj >= .05], D[D.MU_adj <= -.05]
    base = pd.DataFrame({'mu': R.MU - R.QQQ, 'y': R[t] - R.QQQ}).dropna(); base = base[~base.index.isin(evd)]
    return (f"  {t:5s} corr with MU (QQQ-adjusted) {c:+.2f} (non-event days {base.mu.corr(base.y):+.2f}) | slope {sl:+.2f} | when MU >= +5% (n {len(up)}): {t} {up[t + '_adj'].mean():+.2%} adj, {up[t].mean():+.2%} raw"
            f" | when MU <= -5% (n {len(dn)}): {dn[t + '_adj'].mean():+.2%} adj, {dn[t].mean():+.2%} raw | same sign as MU {(np.sign(y) == np.sign(x)).mean():.0%}")
print(f"  MU reaction: mean |move| {D.MU.abs().mean():.1%}, QQQ-adjusted {D.MU_adj.abs().mean():.1%}")
for t in ['ORCL', 'TSLA', 'NVDA', 'SMH']: print(line(t))
for e, a, b in (('2016-21', 2016, 2021), ('2022-23', 2022, 2023), ('2024-26', 2024, 2026)):
    S = D[(D.day.dt.year >= a) & (D.day.dt.year <= b)]
    print(f"  {e} (n {len(S)}): corr MU-ORCL {S.MU_adj.corr(S.ORCL_adj):+.2f}, MU-TSLA {S.MU_adj.corr(S.TSLA_adj):+.2f}, MU-NVDA {S.MU_adj.corr(S.NVDA_adj):+.2f}")
print('\n  last 8 reactions (raw): ' + ' | '.join(f"{r.day:%Y-%m-%d} MU {r.MU:+.1%} ORCL {r.ORCL:+.1%} TSLA {r.TSLA:+.1%}" for r in D.tail(8).itertuples()))
