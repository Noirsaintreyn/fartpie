"""862: expected-move model on large-cap 15m / 30m / 45m / 1h flips (IDEOLOGY 862)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
A = pd.read_pickle('/home/claude/data833/r862_books.pkl'); cost = .0002; out = {}
for tf in ('15m', '30m', '45m', '1h'):
    L = A[A.tf == tf].reset_index(drop=True); X = EM._X(L).values; y = np.log1p(L.run.values); ok = np.isfinite(X).all(1) & np.isfinite(y); mon = L.t.dt.to_period('M'); P = np.full(len(L), np.nan)
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values & ok; tb = (mon == mo).values & ok
        if tr.sum() < 150 or not tb.any(): continue
        a = X[tr]; mu, sd = a.mean(0), a.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(tr.sum()), (a - mu) / sd]
        beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr]); P[tb] = np.c_[np.ones(tb.sum()), (X[tb] - mu) / sd] @ beta
    Z = L.assign(P=P).dropna(subset=['P']).copy(); Z['net'] = Z.pnl - cost; Z['C2n'] = Z.C2 - cost; Z['yr'] = Z.t.dt.year.astype(str)
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26'); Z['q'] = Z.groupby('era').P.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1)
    out[tf] = Z
days = A.t.dt.normalize().nunique()
print(f"{'tf':4s} {'flips':>7s} {'rho':>6s} | top fifth: {'run':>5s} {'flip':>7s} {'C2':>7s} {'n/day':>5s} {'bars held':>9s} | bottom fifth: {'run':>5s} {'flip':>7s} | all flips: {'flip':>7s} {'C2':>7s}")
for tf, Z in out.items():
    T, B = Z[Z.q == 5], Z[Z.q == 1]
    print(f"{tf:4s} {len(Z):7,} {spearmanr(Z.P, Z.run)[0]:+.3f} | {'':10s} {T.run.median():5.1%} {T.net.mean():+7.2%} {T.C2n.mean():+7.2%} {len(T) / Z.t.dt.normalize().nunique():5.1f} {T.bars.median():9.0f} | {'':12s} {B.run.median():5.1%} {B.net.mean():+7.2%} | {'':10s} {Z.net.mean():+7.2%} {Z.C2n.mean():+7.2%}")
print("\ntop fifth, money at the flip by year (bear years 2018 / 2022 in brackets)")
yrs = sorted(set().union(*[Z.yr.unique() for Z in out.values()]))
for tf, Z in out.items():
    T = Z[Z.q == 5]; g = T.groupby('yr').net.mean(); g2 = T.groupby('yr').C2n.mean()
    print(f"  {tf:4s} flip " + ' '.join(f"{('[' if y in ('2018', '2022') else ' ')}{y} {g.get(y, np.nan):+.2%}{(']' if y in ('2018', '2022') else ' ')}" for y in yrs))
    print(f"  {tf:4s} C2   " + ' '.join(f"{('[' if y in ('2018', '2022') else ' ')}{y} {g2.get(y, np.nan):+.2%}{(']' if y in ('2018', '2022') else ' ')}" for y in yrs))
print("\nper unit of risk (flip-entry money / daily ATR%), top fifth:", ' | '.join(f"{tf} {(Z[Z.q == 5].net / Z[Z.q == 5].ATRP).mean():+.3f}" for tf, Z in out.items()))
print("top fifth per day of money (sum of top-fifth flip returns / trading days, equal size):", ' | '.join(f"{tf} {Z[Z.q == 5].net.sum() / Z.t.dt.normalize().nunique():+.3%}" for tf, Z in out.items()))
# overlap: how often a 30m / 45m top-fifth flip is the same move as a 15m or 1h top-fifth flip (same name, flip within the other's life)
for tf in ('30m', '45m'):
    T = out[tf][out[tf].q == 5]
    for o in ('15m', '1h'):
        O = out[o][out[o].q == 5][['tk', 't', 'exit']]; m = T[['tk', 't']].merge(O, on='tk'); hit = m[(m.t_x >= m.t_y - pd.Timedelta('2h')) & (m.t_x <= m.exit)].drop_duplicates(['tk', 't_x'])
        print(f"  {tf} top-fifth flips that sit inside a {o} top-fifth move: {len(hit) / len(T):.0%}")
pd.to_pickle(out, '/home/claude/data833/r862.pkl')
