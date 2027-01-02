"""987 (declared): friend's NQ Zone Long MA20 (trades.csv) vs Rey's NQ prop stack daily file. His code is not run."""
import numpy as np, pandas as pd
F = pd.read_csv('/mnt/user-data/uploads/Lut-NQ-Zone-Long-MA20/trades.csv')
for c in ('entry_bar_utc', 'exit_bar_utc'): F[c] = pd.to_datetime(F[c], utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
F['date'] = pd.to_datetime(F.date); F['net_his'] = F.gross_points - 0.000134 * F.entry; F['net_1pt'] = F.gross_points - 1.0
F['R'] = F.net_his / (F.entry - F.stop + 0.000134 * F.entry); F['hold_min'] = (F.exit_bar_utc - F.entry_bar_utc).dt.total_seconds() / 60
Nq = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); Nq = Nq.sort_values('dt').set_index('dt')
def inside(t, px):
    b = t.floor('5min')
    if b not in Nq.index: return np.nan
    r = Nq.loc[b]; return float(r.low - .25 <= px <= r.high + .25)
F['in_e'] = [inside(t, p) for t, p in zip(F.entry_bar_utc, F.entry)]; F['in_x'] = [inside(t, p) for t, p in zip(F.exit_bar_utc, F.exit)]
print("987 PAIRING: friend's NQ Zone Long MA20 vs Rey's NQ prop stack\n\n(1) FILL CHECK vs our unadjusted NQ 5m bars")
print(f"  entries inside the 5m bar range: {F.in_e.mean():.0%} (checked {F.in_e.notna().sum()} of {len(F)}); exits: {F.in_x.mean():.0%} ({F.in_x.notna().sum()})")
bad = F[(F.in_e == 0) | (F.in_x == 0)]
if len(bad): print("  outside: " + '; '.join(f"{r.date:%Y-%m-%d} e{int(r.in_e) if r.in_e == r.in_e else '?'} x{int(r.in_x) if r.in_x == r.in_x else '?'}" for r in bad.head(12).itertuples()))
print(f"\n(2) STANDALONE: {len(F)} long trades, {F.date.min():%Y-%m-%d} to {F.date.max():%Y-%m-%d} (about {len(F) / 8:.0f} a year)")
print(f"  exits: " + ', '.join(f"{k} {v:.0%}" for k, v in F.reason.value_counts(normalize=True).items()) + f"; hold median {F.hold_min.median():.0f} min (mean {F.hold_min.mean():.0f})")
sp = lambda y: np.where((y >= 2019) & (y <= 2021), 'train 19-21', 'test 18+22+')
for lab, col in (('his cost (0.000134 x entry)', 'net_his'), ('our 1 pt cost', 'net_1pt')):
    g = F[col]; print(f"  {lab}: win {(g > 0).mean():.0%}, mean {g.mean():+.1f} pts, median {g.median():+.1f}, total {g.sum():+,.0f} pts, t {g.mean() / g.std() * np.sqrt(len(g)):.1f}")
print(f"  net R mean {F.R.mean():+.2f} (median {F.R.median():+.2f}); avg stop distance {(F.entry - F.stop).mean():.1f} pts, avg target distance {(F.target - F.entry).mean():.1f} pts")
for k, g in F.groupby(sp(F.date.dt.year)): print(f"    {k}: n {len(g)} win {(g.net_his > 0).mean():.0%} mean {g.net_his.mean():+.1f} pts R {g.R.mean():+.2f}")
eras = [(2018, 2019, '2018-19'), (2020, 2021, '2020-21'), (2022, 2022, '2022'), (2023, 2024, '2023-24'), (2025, 2026, '2025-26')]
print("    eras: " + ' | '.join(f"{nm} n {len(g)} win {(g.net_his > 0).mean():.0%} {g.net_his.mean():+.1f} pts R {g.R.mean():+.2f}" for a, b, nm in eras for g in [F[F.date.dt.year.between(a, b)]]))
# ---------------- pairing ----------------
P = pd.read_csv('/home/claude/data986b/rey_nq_daily_pnl.csv', parse_dates=['date']).set_index('date').points
Fd = F.groupby('date').net_his.sum().reindex(P.index).fillna(0); td = Fd != 0
print(f"\n(3) PAIRING ({len(P)} days; he trades on {td.sum()} of them)")
print(f"  daily correlation, all days: {P.corr(Fd):+.3f}; on his trade days: {P[td].corr(Fd[td]):+.3f}")
L = td & (Fd < 0); W = td & (Fd > 0)
print(f"  Rey's day when he LOSES: mean {P[L].mean():+.1f} pts, Rey also loses {(P[L] < 0).mean():.0%} (n {L.sum()}); when he WINS: mean {P[W].mean():+.1f}, Rey loses {(P[W] < 0).mean():.0%}; Rey loses on {(P < 0).mean():.0%} of all days (mean {P.mean():+.1f})")
Nr = Nq[Nq.rth].copy(); Nr['day'] = pd.to_datetime(Nr.day).dt.normalize()
dd = Nr.groupby('day').agg(o=('open', 'first'), h=('high', 'max'), l=('low', 'min'), c=('close', 'last')); dd['rng'] = dd.h - dd.l; dd['adr'] = dd.rng.rolling(14).mean().shift(1)
dd['cl'] = (dd.c - dd.l) / dd.rng; dd['body'] = (dd.c - dd.o).abs() / dd.rng; dd = dd.reindex(P.index)
near_open = dd.body <= .2; near_ext = ((dd.cl >= .8) | (dd.cl <= .2)) & ~near_open; other = ~near_open & ~near_ext
print("  by Rey's day types (his net pts on his trade days / Rey's pts those days):")
for lab, m in (('trend (closes near extreme)', near_ext), ('chop (closes near the open)', near_open), ('other', other)):
    g = F[F.date.isin(P.index[m])]; print(f"    {lab:28s} his trades {len(g):3d}: win {(g.net_his > 0).mean():.0%}, {g.net_his.mean():+.1f} pts ({(g.net_his / dd.adr.reindex(g.date).values).mean() * 100:+.1f}% of ADR) | Rey {P[m & td].mean():+.1f} pts")
rq = pd.qcut(dd.rng / dd.adr, 3, labels=['low range', 'mid', 'high range'])
print("    by range: " + ' | '.join(f"{k}: his {F[F.date.isin(P.index[rq == k])].net_his.mean():+.1f} pts (n {F.date.isin(P.index[rq == k]).sum()})" for k in ['low range', 'mid', 'high range']))
mins = F.entry_bar_utc.dt.hour * 60 + F.entry_bar_utc.dt.minute
print("  his entry times (ET): " + ' | '.join(f"{a}: {((mins >= lo) & (mins < hi)).mean():.0%}" for a, lo, hi in (('09:30-10:05', 570, 605), ('10:05-12:00', 605, 720), ('12:00-16:00', 720, 960))) + " (Rey: 26% / 26% / 22%, plus 27% overnight legs)")
def book(s):
    eq = s.cumsum(); d = (eq - eq.cummax()).min(); m = s.resample('ME').sum(); return s.sum(), d, s.sum() / abs(d) if d < 0 else np.inf, m.min()
s_scale = P.std() / Fd[td].std()
print(f"\n  COMBINED BOOK (additive points; his leg at 1 contract, and scaled x{s_scale:.1f} so a trade day's swing matches Rey's daily swing)")
res = {}
for per, msk in (('2018-21', P.index.year <= 2021), ('2022+', P.index.year >= 2022), ('all', P.index.year > 0)):
    a = book(P[msk]); b = book((P + Fd)[msk]); c = book((P + s_scale * Fd)[msk]); res[per] = (b[2] > a[2], c[2] > a[2])
    print(f"    {per}: Rey alone total {a[0]:+,.0f} maxDD {a[1]:,.0f} ret/|DD| {a[2]:.1f} worst month {a[3]:+,.0f} | +his x1 ret/|DD| {b[2]:.1f} (DD {b[1]:,.0f}) | +his x{s_scale:.1f} total {c[0]:+,.0f} maxDD {c[1]:,.0f} ret/|DD| {c[2]:.1f} worst month {c[3]:+,.0f}")
corr_ok = abs(P.corr(Fd)) < .2; chop_ok = F[F.date.isin(P.index[near_open])].net_his.mean() > 0
print(f"\nPAIRS WELL: corr<0.2 {'YES' if corr_ok else 'NO'} | makes money on chop {'YES' if chop_ok else 'NO'} | combined ret/|DD| better at both sizes in 2018-21 {'YES' if all(res['2018-21']) else 'NO'} and 2022+ {'YES' if all(res['2022+']) else 'NO'} -> {'YES' if corr_ok and chop_ok and all(res['2018-21']) and all(res['2022+']) else 'NO'}")
F.to_pickle('/home/claude/data986b/friend_trades_checked.pkl')
