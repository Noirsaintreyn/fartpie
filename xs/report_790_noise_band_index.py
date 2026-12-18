"""790: Zarattini-Aziz-Barbon (2024) noise-band intraday momentum, exact rules, on QQQ 5m (NQ points) and SPY 15m. Declared in IDEOLOGY.md before results."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
UP = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'
def load(f, step):
    d = pd.read_parquet(UP + f); d['dt'] = pd.to_datetime(d.datetime).dt.tz_localize('UTC').dt.tz_convert('America/New_York').dt.tz_localize(None)
    m = d.dt.dt.hour * 60 + d.dt.dt.minute; d = d[(m >= 570) & (m < 960) & (d.dt.dt.dayofweek < 5)].drop_duplicates('dt').sort_values('dt').reset_index(drop=True)
    d['end'] = d.dt + pd.Timedelta(minutes=step); d['day'] = d.dt.dt.normalize(); d['slot'] = (d.end.dt.hour * 60 + d.end.dt.minute)
    return d
def run(d, cost_fn, lev=None):
    days = sorted(d.day.unique()); G = {k: g for k, g in d.groupby('day')}
    mv = {}; out = []; prev_close = None
    for di, day in enumerate(days):
        g = G[day]
        if len(g) < 20: prev_close = g.close.iloc[-1]; continue
        o = g.open.iloc[0]; c = g.close.values; slots = g.slot.values
        tp = (g.high + g.low + g.close).values / 3; v = g.volume.values.astype(float); vw = np.cumsum(tp * v) / np.maximum(np.cumsum(v), 1)
        mv[day] = dict(zip(slots, np.abs(c / o - 1)))
        hist = [mv[x] for x in days[max(0, di - 14):di] if x in mv]
        if len(hist) < 14 or prev_close is None: prev_close = c[-1]; continue
        sig = {s: np.mean([h[s] for h in hist if s in h]) for s in slots}
        ub_b, lb_b = max(o, prev_close), min(o, prev_close)
        pos, ent, trades = 0, None, []
        dec = [(i, s) for i, s in enumerate(slots) if s >= 600 and s <= 930 and s % 30 == 0]
        for i, s in dec:
            ub, lb = ub_b * (1 + sig[s]), lb_b * (1 - sig[s]); px = c[i]
            if pos == 1 and px < max(ub, vw[i]): trades.append((1, ent, px)); pos = 0
            elif pos == -1 and px > min(lb, vw[i]): trades.append((-1, ent, px)); pos = 0
            if pos == 0:
                if px > ub: pos, ent = 1, px
                elif px < lb: pos, ent = -1, px
        if pos: trades.append((pos, ent, c[-1]))
        L = lev(day) if lev else 1.0
        for sd, e, x in trades: out.append(dict(day=day, side=sd, ent=e, ret=sd * (x / e - 1), lev=L))
        prev_close = c[-1]
    return pd.DataFrame(out), days
def report(T, days, unit, conv, title, cost):
    print(f"\n  {title}")
    eras = (('2018', 2018, 2018), ('2019-21 train', 2019, 2021), ('2022-23', 2022, 2023), ('2024-26', 2024, 2026), ('after pub (May 2024+)', None, None), ('ALL', 2018, 2026))
    for side_nm, S in (('long+short', T), ('long-only', T[T.side == 1])):
        for en, a, b in eras:
            X = S[(S.day >= '2024-05-01')] if a is None else S[S.day.dt.year.between(a, b)]
            dd = [x for x in days if (pd.Timestamp(x) >= pd.Timestamp('2024-05-01') if a is None else a <= pd.Timestamp(x).year <= b)]
            pnl = (X.assign(p=conv(X) - cost(X)).groupby('day').p.sum()).reindex(pd.DatetimeIndex(dd)).fillna(0)
            if not len(X): continue
            cum = pnl.cumsum(); mdd = (cum - cum.cummax()).min(); sh = pnl.mean() / pnl.std() * np.sqrt(252) if pnl.std() > 0 else np.nan
            print(f"   {side_nm:10s} {en:22s} trades {len(X):5d} win {((conv(X) - cost(X)) > 0).mean():.0%} | per day {pnl.mean():+.2f}{unit} total {pnl.sum():+,.0f}{unit} | Sharpe {sh:+.2f} | max DD {mdd:,.0f}{unit}")
Q = load('QQQ_5m_2018-01-01_2026-10-09.parquet', 5); TQ, dQ = run(Q, None)
TQ['ptsx'] = TQ.ret * TQ.ent * 41
report(TQ, dQ, ' pts', lambda X: X.ptsx, 'QQQ 5m -> NQ-equivalent points per contract, net 0.75 pt per round trip', lambda X: 0.75)
S15 = load('SPY_15m_2018-01-01_2026-08-15.parquet', 15)
dr = S15.groupby('day').close.last().pct_change(); vol14 = dr.rolling(14).std().shift(1)
TS, dS = run(S15, None, lev=lambda day: float(min(4.0, 0.02 / vol14.get(day, np.nan))) if vol14.get(day, np.nan) == vol14.get(day, np.nan) and vol14.get(day, 0) > 0 else 1.0)
report(TS, dS, '%', lambda X: X.ret * 100, 'SPY 15m, % at 1x, net 2bp per round trip', lambda X: 0.02)
report(TS, dS, '%', lambda X: X.ret * 100 * X.lev, "SPY 15m, % with the paper's vol-target sizing (2% / 14-day vol, max 4x), net 2bp x leverage", lambda X: 0.02 * X.lev)
G = pd.read_parquet('live_data/greeks_daily.parquet'); g = G[G.tk == 'QQQ'].set_index('d').gamma_net.sort_index(); g.index = pd.to_datetime(g.index)
k = g.index.searchsorted(TQ.day.values, side='left') - 1; TQ['GNEG'] = np.where(k >= 0, g.values[np.clip(k, 0, None)] < 0, np.nan)
print('\n  QQQ dealer gamma at the prior close (info): NQ pts per trade net')
for en, a, b in (('2018', 2018, 2018), ('2019-21', 2019, 2021), ('2022-23', 2022, 2023), ('2024-26', 2024, 2026)):
    X = TQ[TQ.day.dt.year.between(a, b)]; p = X.ptsx - 0.75
    print(f"   {en:8s} negative gamma {p[X.GNEG == 1].mean():+.2f} (n{int((X.GNEG == 1).sum())}) | positive {p[X.GNEG == 0].mean():+.2f} (n{int((X.GNEG == 0).sum())})")
# ---- info: daily correlation with the NQ prop algo's Rule A leg (logged trades, live_data/nq_rule_a_trades.csv)
RA = pd.read_csv('live_data/nq_rule_a_trades.csv', parse_dates=['day']).groupby('day').net_pts.sum()
NB = (TQ.assign(p=TQ.ptsx - 0.75).groupby('day').p.sum()).reindex(pd.DatetimeIndex(dQ)).fillna(0)
J = pd.concat([NB.rename('NB'), RA.reindex(NB.index).fillna(0).rename('RA')], axis=1)
print(f"\n  vs Rule A (NQ prop leg, {int((J.RA != 0).sum())} trade days): daily corr {J.NB.corr(J.RA):+.2f}; on Rule A trade days the noise band made {J[J.RA != 0].NB.mean():+.2f} pts/day vs {J[J.RA == 0].NB.mean():+.2f} on the others")
for en, a, b in (('2018', 2018, 2018), ('2019-21', 2019, 2021), ('2022-23', 2022, 2023), ('2024-26', 2024, 2026)):
    s = J[J.index.year.to_series(index=J.index).between(a, b)]; t = s.NB + s.RA; cum = t.cumsum()
    print(f"   {en:8s} Rule A {s.RA.sum():+,.0f} pts | noise band {s.NB.sum():+,.0f} | both {t.sum():+,.0f} (max DD {(cum - cum.cummax()).min():,.0f}; Rule A alone {(s.RA.cumsum() - s.RA.cumsum().cummax()).min():,.0f})")
