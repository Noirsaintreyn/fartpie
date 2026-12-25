"""883c: the FX leg of the month-end hedge hypothesis + leads (quarter-ends, size, local REL, stocks after the fix) (IDEOLOGY 883c)."""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from zoneinfo import ZoneInfo
Y = pd.read_pickle('/home/claude/data883/yf883_daily.pkl'); C = {k: v.Close.rename(k) for k, v in Y.items()}
for k in C: C[k].index = pd.to_datetime(C[k].index).tz_localize(None).normalize()
us = C['SPY'].dropna(); tdays = us.index
mon = pd.Series(tdays, index=tdays).groupby(tdays.to_period('M')); EV = []
def mtd(s, a, b):
    s = s.dropna(); x0 = s[s.index <= a]; x1 = s[s.index <= b]
    return np.nan if not len(x0) or not len(x1) or (b - x1.index[-1]).days > 4 else x1.iat[-1] / x0.iat[-1] - 1
for m, s in mon:
    if len(s) < 10 or s.iloc[0] < pd.Timestamp('2010-01-01'): continue
    ld, ld1 = s.iloc[-1], s.iloc[-2]; p0 = tdays[tdays < s.iloc[0]][-1]; e = dict(m=str(m), ld=ld, ld1=ld1, p0=p0, spym=mtd(us, p0, ld1))
    for k in ['ACWX', 'EFA', '^STOXX50E', '^FTSE', '^N225']: e['rel_' + k] = e['spym'] - mtd(C[k], p0, ld1)
    for k in ['EURUSD=X', 'GBPUSD=X', 'JPY=X', 'DX-Y.NYB']:
        f = C[k].dropna(); a, b = f[f.index <= ld1], f[f.index <= ld]
        e['fx_' + k] = (b.iat[-1] / a.iat[-1] - 1) if len(a) and len(b) and b.index[-1] == ld and a.index[-1] < ld else np.nan
        nx = f[f.index > ld]; e['fxn_' + k] = (nx.iat[0] / b.iat[-1] - 1) if len(nx) and len(b) else np.nan
    e['fix'] = pd.Timestamp(f"{ld:%Y-%m-%d} 16:00", tz=ZoneInfo('Europe/London')).tz_convert(ZoneInfo('America/New_York')).tz_localize(None); EV.append(e)
E = pd.DataFrame(EV); E['yr'] = E.ld.dt.year; E['era'] = np.select([E.yr <= 2014, E.yr <= 2018, E.yr <= 2021], ['10-14', '15-18', '19-21'], '22-26'); E['qe'] = E.ld.dt.month.isin([3, 6, 9, 12])
print(f"(a) HIS FX LEG - month-ends {len(E)} ({E.ld.min():%Y-%m} .. {E.ld.max():%Y-%m}); bps per event, rule = long the home currency when the S&P beat the home index MTD")
for pair, rel, sgn, lab in (('EURUSD=X', 'rel_^STOXX50E', 1, 'EUR vs EuroStoxx50'), ('GBPUSD=X', 'rel_^FTSE', 1, 'GBP vs FTSE'), ('JPY=X', 'rel_^N225', -1, 'JPY vs Nikkei (USDJPY short)'), ('DX-Y.NYB', 'rel_ACWX', -1, 'DXY vs ACWX (short DXY)')):
    for col, wl in (('fx_', 'LD'), ('fxn_', 'LD+1 (retrace?)')):
        X = E.dropna(subset=[col + pair, rel]); p = np.sign(X[rel]) * sgn * X[col + pair] * 1e4; t = p.mean() / (p.std() / np.sqrt(len(p)))
        print(f"  {lab:30s} {wl:16s} {p.mean():+6.1f} bps (t {t:+.2f}, win {(p > 0).mean():.0%}, n {len(p)}) | " + ' '.join(f"{e} {g.mean():+.1f}" for e, g in p.groupby(X.era)))
X = E.dropna(subset=['fx_EURUSD=X']); p = np.sign(X['rel_^STOXX50E']) * X['fx_EURUSD=X'] * 1e4; print("  EUR by year: " + ' '.join(f"{y} {g.sum():+.0f}" for y, g in p.groupby(X.yr)))
# hourly EURUSD into / after the fix (2024-03+)
H = pd.read_pickle('/home/claude/data883/yf883_fx1h.pkl'); eu = H['EURUSD=X'].Close.dropna(); eu.index = eu.index.tz_convert('Europe/London').tz_localize(None); rows = []
for _, r in E[E.ld >= eu.index.min()].iterrows():
    d = r.ld; a = eu[(eu.index >= d + pd.Timedelta('10h')) & (eu.index < d + pd.Timedelta('11h'))]; f = eu[(eu.index >= d + pd.Timedelta('16h')) & (eu.index < d + pd.Timedelta('17h'))]; z = eu[(eu.index >= d + pd.Timedelta('20h')) & (eu.index < d + pd.Timedelta('22h'))]
    if len(a) and len(f) and len(z): rows.append(dict(s=np.sign(r['rel_^STOXX50E']), pre=f.iat[0] / a.iat[0] - 1, post=z.iat[0] / f.iat[0] - 1))
if rows:
    R = pd.DataFrame(rows); print(f"  EURUSD hourly 2024-03+ (n {len(R)}): 10:00 -> 16:00 London {(R.s * R.pre).mean() * 1e4:+.1f} bps (win {((R.s * R.pre) > 0).mean():.0%}) | 16:00 -> 20:00 {(R.s * R.post).mean() * 1e4:+.1f} bps")
# (b) NQ leads 2014+
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt); n['day'] = pd.to_datetime(n.day).dt.normalize(); nb = n.set_index('dt').sort_index()
def nq_move(day, a, b):
    x = nb[nb.day == day]; x = x[(x.index >= a) & (x.index < b)]
    return np.nan if len(x) < 3 or x.roll.any() else x.close.iat[-1] - x.open.iat[0]
N = E[(E.ld >= '2014-01-01') & (E.ld <= nb.index.max())].copy()
for k, r in N.iterrows(): N.loc[k, 'am'] = nq_move(r.ld, r.ld + pd.Timedelta('9h30min'), r.fix); N.loc[k, 'pm'] = nq_move(r.ld, r.fix, r.ld + pd.Timedelta('16h'))
N['erb'] = np.select([N.yr <= 2016, N.yr <= 2019, N.yr <= 2021, N.yr <= 2023], ['14-16', '17-19', '20-21', '22-23'], '24-26')
N['mag'] = [np.nan if i < 12 else int(abs(v) >= N.rel_ACWX.abs().iloc[max(0, i - 36):i].quantile(2 / 3)) for i, v in enumerate(N.rel_ACWX)]
print(f"\n(b) NQ LEADS, month-ends {N.am.notna().sum()} ({N.ld.min():%Y-%m} .. {N.ld.max():%Y-%m}), NQ points per contract")
for leg, col, sig in (('afternoon fix -> close, REL (USD, ACWX)', 'pm', 'rel_ACWX'), ('afternoon fix -> close, REL local (EuroStoxx50)', 'pm', 'rel_^STOXX50E'), ('morning open -> fix, SPY MTD', 'am', 'spym'), ('morning open -> fix, REL (ACWX)', 'am', 'rel_ACWX')):
    X = N.dropna(subset=[col, sig]).copy(); X['p'] = -np.sign(X[sig]) * X[col]; t = X.p.mean() / (X.p.std() / np.sqrt(len(X)))
    print(f"  {leg:46s} {X.p.mean():+6.1f} pts (t {t:+.2f}, win {(X.p > 0).mean():.0%}, n {len(X)}) | " + ' '.join(f"{e} {g.p.mean():+.1f}" for e, g in X.groupby('erb'))
          + f" | quarter-end {X[X.qe].p.mean():+.1f} (n {X.qe.sum()}) vs other {X[~X.qe].p.mean():+.1f} | big |REL| {X[X.mag == 1].p.mean():+.1f} vs rest {X[X.mag == 0].p.mean():+.1f}")
# (c) stocks after the fix
A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; A = A[(A.book == 'lc') & (A.side == 1)].copy(); A['t'] = pd.to_datetime(A.t); A['day'] = A.t.dt.normalize(); A['net'] = A.pnl - .0002
Em = E.set_index('ld'); A['isld'] = A.day.isin(Em.index); A['fixd'] = A.day.map(Em.fix); A['post'] = np.where(A.isld, A.t >= A.fixd, A.t.dt.hour >= 11); A['rel'] = A.day.map(Em.rel_ACWX)
A['yr'] = A.t.dt.year; A['split'] = np.where(A.yr.between(2019, 2021), 'train', 'test')
print("\n(c) STOCKS: large-cap bull vector flips entering after the fix (other days: after 11:00), net to the vector exit")
for tf in ('15m', '1h'):
    x = A[(A.tf == tf) & A.post]
    for st, m_ in (('LD, flow buys US (REL < 0)', x.isld & (x.rel < 0)), ('LD, flow sells US (REL > 0)', x.isld & (x.rel > 0)), ('other days', ~x.isld)):
        y = x[m_]; print(f"  {tf} {st:28s} n {len(y):6d} {y.net.mean():+.2%} | win {(y.net > 0).mean():.0%} | train {y[y.split == 'train'].net.mean():+.2%} test {y[y.split == 'test'].net.mean():+.2%} | "
                         + ' '.join(f"{yy} {g.net.mean():+.1%}" for yy, g in y.groupby('yr')) if 'LD' in st else f"  {tf} {st:28s} n {len(y):6d} {y.net.mean():+.2%} | win {(y.net > 0).mean():.0%} | train {y[y.split == 'train'].net.mean():+.2%} test {y[y.split == 'test'].net.mean():+.2%}")
E.to_pickle('/home/claude/data883/events883c.pkl')
