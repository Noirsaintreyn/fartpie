"""986c: shareable summary stats of Rey's NQ prop stack in the friend's format (no rules). Descriptive."""
import numpy as np, pandas as pd
T = pd.read_pickle('/home/claude/data986b/rey_nq_trades_private.pkl'); P = pd.read_csv('/home/claude/data986b/rey_nq_daily_pnl.csv', parse_dates=['date']).set_index('date').points
k = 0.10 / (P.std() * np.sqrt(252)); pct = P * k
def dd_info(s):
    eq = s.cumsum(); peak = eq.cummax(); dd = eq - peak; tr = dd.idxmin(); pk = eq.loc[:tr].idxmax(); rec = eq.loc[tr:][eq.loc[tr:] >= eq.loc[pk]]
    return dd.min(), pk, tr, (rec.index[0] if len(rec) else None)
print("Scaled to 10% yearly volatility, fixed size (additive), 1 NQ contract per trade before scaling")
for lab, a in (('full (Feb 2018 - Jan 2026)', '2018-02-01'), ('since Jul 2021', '2021-07-01'), ('since 2024', '2024-01-01')):
    s = pct.loc[a:]; d, pk, tr, rc = dd_info(s); m = s.resample('ME').sum()
    print(f"  {lab}: total {s.sum():+.1%}, Sharpe {s.mean() / s.std() * np.sqrt(252):.1f}, months positive {(m > 0).sum()} of {len(m)}, worst month {m.min():+.1%} ({m.idxmin():%b %Y}); "
          f"worst drawdown {d:.1%} ({pk:%b %d %Y} -> {tr:%b %d %Y}, recovered {rc:%b %Y})" if rc is not None else f" ... worst drawdown {d:.1%} ({pk:%b %d %Y} -> {tr:%b %d %Y}, not recovered)")
# top 3 drawdown episodes full sample
eq = pct.cumsum(); peak = eq.cummax(); dd = eq - peak; ep = (dd == 0).cumsum(); E = dd.groupby(ep).agg(['min', 'idxmin']); E = E[E['min'] < 0].nsmallest(5, 'min')
print("  worst drawdown episodes: " + ' | '.join(f"{r['min']:.1%} trough {r['idxmin']:%b %Y}" for _, r in E.iterrows()))
# FOMC days
FOMC = pd.to_datetime("""2018-01-31 2018-03-21 2018-05-02 2018-06-13 2018-08-01 2018-09-26 2018-11-08 2018-12-19 2019-01-30 2019-03-20 2019-05-01 2019-06-19 2019-07-31 2019-09-18 2019-10-30 2019-12-11 2020-01-29 2020-03-03 2020-04-29 2020-06-10 2020-07-29 2020-09-16 2020-11-05 2020-12-16 2021-01-27 2021-03-17 2021-04-28 2021-06-16 2021-07-28 2021-09-22 2021-11-03 2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14 2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13 2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18 2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10""".split())
f = P.index.isin(FOMC); print(f"  FOMC decision days: {P[f].mean() / P.std():+.2f} sd/day (n {f.sum()}) vs other days {P[~f].mean() / P.std():+.2f}")
nfp = (P.index.weekday == 4) & (P.index.day <= 7); print(f"  first Fridays (jobs report proxy): {P[nfp].mean() / P.std():+.2f} sd/day (n {nfp.sum()}) vs other {P[~nfp].mean() / P.std():+.2f}")
Nq = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); Nq = Nq[Nq.rth].copy(); Nq['day'] = pd.to_datetime(Nq.day).dt.normalize()
dd_ = Nq.groupby('day').agg(h=('high', 'max'), l=('low', 'min')); adr = (dd_.h - dd_.l).rolling(14).mean().shift(1).reindex(P.index); rel = adr / adr.rolling(252, min_periods=120).median()
vt = pd.qcut(rel, 3, labels=['quiet', 'normal', 'high-vol']); print("  vol regime (ADR vs its 1-year median): " + ' | '.join(f"{v} {P[vt == v].mean() / P.std():+.2f} sd/day" for v in ['quiet', 'normal', 'high-vol']))
print(f"  years: " + ' | '.join(f"{y} {pct[pct.index.year == y].sum():+.0%}" for y in range(2018, 2026)))
M = T.groupby(['day', 'model']).pts.sum().unstack().reindex(P.index).fillna(0); C = M.corr().to_numpy(copy=True); np.fill_diagonal(C, np.nan)
print(f"  models in the stack: {M.shape[1]}; pairwise daily correlation median {np.nanmedian(C):.2f}, max {np.nanmax(C):.2f}; each model vs the rest: " + ', '.join(f"{(M[c].corr(M.drop(columns=c).sum(axis=1))):.2f}" for c in M.columns))
print(f"  trades/day {len(T) / len(P):.1f}; days with a trade {(T.groupby('day').size().reindex(P.index).fillna(0) > 0).mean():.0%}; correlation of daily P&L with NQ's daily change: see report 170 (~0)")
