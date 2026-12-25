"""886: month-end flow size gate on 5m vectors (NQ, QQQ, SPY) + live book gate on its 15m candidates only (IDEOLOGY 886)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '/home/claude/wt_main')
from vector_pine import run_state_machine
E = pd.read_pickle('/home/claude/data883/events883c.pkl'); E = E[E.ld < '2026-12-01'].reset_index(drop=True); Em = E.set_index('ld')
def flips(H, cost, pts):
    reg = np.asarray(run_state_machine(H[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(H))))[0])
    c = H.close.values; dv = H.index.normalize().values; last = np.r_[dv[1:] != dv[:-1], True]; bl = H.index[1] - H.index[0] if len(H) > 1 else pd.Timedelta('5min'); out = []
    roll = H['roll'].values if 'roll' in H else np.zeros(len(H), bool)
    for i in range(30, len(H)):
        s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        if not s or last[i] or roll[i]: continue
        j = i + 1
        while j < len(H) and reg[j] == reg[i] and not last[j] and dv[j] == dv[i]: j += 1
        if j >= len(H) or dv[j] != dv[i]: continue
        out.append(dict(day=pd.Timestamp(dv[i]), end=H.index[i] + pd.Timedelta('5min'), side=s, r=s * (c[j] - c[i]) - cost if pts else s * (c[j] / c[i] - 1) - cost, hold=j - i))
    return pd.DataFrame(out)
def tag(F):
    F = F.copy(); F['isld'] = F.day.isin(Em.index); fx = F.day.map(Em.fix); F['pm'] = F.isld & (F.end > fx)
    sig = np.where(F.pm, F.day.map(Em.rel_ACWX), F.day.map(Em.spym)); F['al'] = F.isld & (F.side == -np.sign(sig)); F['ag'] = F.isld & (F.side == np.sign(sig)); F['yr'] = F.day.dt.year
    F['era'] = np.select([F.yr <= 2017, F.yr <= 2019, F.yr <= 2021, F.yr <= 2023], ['14-17', '18-19', '20-21', '22-23'], '24-26'); F['split'] = np.where(F.yr.between(2019, 2021), 'train', 'test'); return F
GATES = (('BASE', 1, 1), ('G1 x1.5', 1.5, 1), ('G2 x2', 2, 1), ('G3 x1.5 / x.5', 1.5, .5), ('G4 x2 / skip', 2, 0))
def report(F, lab, unit):
    fmt_ = (lambda v: f"{v:+.2f}") if unit == 'pts' else (lambda v: f"{v:+.3%}")
    for side_lab, sub in (('both sides', F), ('long-only', F[F.side == 1]), ('short-only', F[F.side == -1])):
        a, g_, o = sub[sub.al], sub[sub.ag], sub[~sub.isld]
        print(f"  {lab} {side_lab:10s} n {len(sub):,} | LD aligned {len(a)} {fmt_(a.r.mean())} (train {fmt_(a[a.split == 'train'].r.mean())} test {fmt_(a[a.split == 'test'].r.mean())}) | "
              f"LD against {len(g_)} {fmt_(g_.r.mean())} | other days {fmt_(o.r.mean())}")
        for gname, al, ag in GATES:
            m = np.where(sub.al, al, np.where(sub.ag, ag, 1.0)); p = sub.r.values * m; D = pd.Series(p).groupby(sub.day.values).sum(); D = D.reindex(pd.bdate_range(sub.day.min(), sub.day.max()), fill_value=0)
            eq = D.cumsum(); yrs = len(D) / 252; ers = sorted(sub.era.unique())
            k = 1 if unit == 'pts' else 100; u = ' pts' if unit == 'pts' else '%'
            print(f"      {gname:14s} per yr {k * D.sum() / yrs:+9.1f}{u} | Sharpe {D.mean() / D.std() * np.sqrt(252):5.2f} | max DD {k * (eq - eq.cummax()).min():+.1f}{u} | "
                  + ' '.join(f"{e} {k * pd.Series(p)[(sub.era == e).values].sum() / max(1, sub[sub.era == e].yr.nunique()):+.1f}" for e in ers))
# (a) NQ 5m
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt); H = n.set_index('dt').sort_index()[['open', 'high', 'low', 'close', 'roll']]
F = tag(flips(H, .75, True)); F = F[F.day >= '2014-01-01']; print(f"(a) NQ 5m vector book, flat 16:00: {len(F):,} flips, median hold {F.hold.median():.0f} bars; month-end flips {F.isld.sum()}"); report(F, 'NQ 5m', 'pts')
# (b) QQQ / SPY 5m
for f, nm in (('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/QQQ_5m_2018-01-01_2026-10-09.parquet', 'QQQ 5m'), ('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/SPY_5m_2021-01-01_2026-08-15.parquet', 'SPY 5m')):
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[(b.index.time >= pd.Timestamp('09:30').time()) & (b.index.time < pd.Timestamp('16:00').time())]
    F = tag(flips(b, .0002, False)); print(f"\n(b) {nm} vector book, flat 16:00: {len(F):,} flips {F.day.min():%Y-%m} .. {F.day.max():%Y-%m}, median hold {F.hold.median():.0f} bars; month-end flips {F.isld.sum()}"); report(F, nm, 'pct')
