"""887: forced-flow scan on NQ (IDEOLOGY 887)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
n = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet'); n = n[n.rth].copy(); n['dt'] = pd.to_datetime(n.dt); n['day'] = pd.to_datetime(n.day).dt.normalize()
n['hm'] = n.dt.dt.hour * 60 + n.dt.dt.minute
def px(g, hm, col='close'):
    x = g[g.hm == hm]; return x[col].iat[0] if len(x) else np.nan
rows = []
for d, g in n.groupby('day'):
    if g.hm.max() < 15 * 60 + 55 or g.hm.min() > 9 * 60 + 30: continue
    rows.append(dict(day=d, o=px(g, 570, 'open'), p1030=px(g, 625), p1200=px(g, 715), p1530=px(g, 925), p1545=px(g, 940), c=px(g, 955), roll=bool(g.roll.any())))
D = pd.DataFrame(rows).set_index('day'); D = D[~D.roll].drop(columns='roll'); D['yr'] = D.index.year
D['era'] = np.select([D.yr <= 2017, D.yr <= 2019, D.yr <= 2021, D.yr <= 2023], ['14-17', '18-19', '20-21', '22-23'], '24-26'); D['split'] = np.where(D.yr.between(2019, 2021), 'train', 'test')
nx = D.shift(-1); D['n_o'], D['n_1030'], D['n_c'] = nx.o, nx.p1030, nx.c
OUT = []
def rep(name, p, idx):
    p = pd.Series(p, index=idx).dropna(); p = p[p.index.isin(D.index)]
    if len(p) < 8: print(f"  {name:66s} n {len(p)} (too few)"); return
    X = D.loc[p.index]; t = p.mean() / (p.std() / np.sqrt(len(p))) if p.std() > 0 else 0; er = p.groupby(X.era).mean(); tr, te = p[X.split == 'train'].mean(), p[X.split == 'test'].mean()
    ok = tr > 0 and te > 0 and (er > 0).sum() >= 4
    print(f"  {name:66s} {p.mean():+7.2f} pts (t {t:+.2f}, win {(p > 0).mean():.0%}, n {len(p)}) | train {tr:+.1f} test {te:+.1f} | " + ' '.join(f"{e} {v:+.1f}" for e, v in er.items()) + f"{'  <== CONSISTENT' if ok else ''}")
    OUT.append(dict(rule=name, mean=p.mean(), t=t, n=len(p), ok=ok))
print("F1 LEVERAGED-ETF REBALANCE (daily)")
mv = D.p1530 - D.o; top = mv.abs() >= mv.abs().rolling(250, min_periods=120).quantile(2 / 3).shift(1)
rep('15:30 -> 16:00 with the day (09:30 -> 15:30)', np.sign(mv) * (D.c - D.p1530) - .75, D.index)
rep('15:45 -> 16:00 with the day', np.sign(D.p1545 - D.o) * (D.c - D.p1545) - .75, D.index)
rep('15:30 -> 16:00 with the day, |move| top third', (np.sign(mv) * (D.c - D.p1530) - .75)[top], D.index[top])
rep('  same, up days only (long)', (np.sign(mv) * (D.c - D.p1530) - .75)[top & (mv > 0)], D.index[top & (mv > 0)])
rep('  same, down days only (short)', (np.sign(mv) * (D.c - D.p1530) - .75)[top & (mv < 0)], D.index[top & (mv < 0)])
print("F2 OPTIONS EXPIRATION")
days = D.index; mon = pd.Series(days, index=days).groupby(days.to_period('M'))
opex = []
for m, s in mon:
    fr = pd.date_range(m.start_time, m.end_time, freq='W-FRI'); f3 = fr[2] if len(fr) >= 3 else None
    if f3 is None: continue
    cand = s[s <= f3]; opex.append(cand.iloc[-1] if len(cand) else None)
opex = pd.DatetimeIndex([x for x in opex if x is not None]); qw = opex[opex.month.isin([3, 6, 9, 12])]
def week_ret(fri, after=False):
    wk = days[(days > fri - pd.Timedelta('7D')) & (days <= fri)] if not after else days[(days > fri) & (days <= fri + pd.Timedelta('7D'))]
    return (D.c[wk[-1]] - D.o[wk[0]]) if len(wk) >= 3 else np.nan
for lab, ox in (('all months', opex), ('quad-witching months', qw)):
    rep(f'(a) OPEX week long Mon open -> Fri close [{lab}]', [week_ret(f) - .75 for f in ox], ox)
    rep(f'(b) week after OPEX short [{lab}]', [-(week_ret(f, True)) - .75 for f in ox], ox)
    rep(f'(c) OPEX Friday: fade 09:30 -> 12:00 from 12:00 -> 16:00 [{lab}]', [(-np.sign(D.p1200[f] - D.o[f]) * (D.c[f] - D.p1200[f]) - .75) if f in D.index else np.nan for f in ox], ox)
allw = [D.c[w.iloc[-1]] - D.o[w.iloc[0]] for _, w in pd.Series(days, index=days).groupby(days.to_period('W-FRI')) if len(w) >= 3]; print(f"     (reference: the average week open -> close {np.mean(allw):+.1f} pts)")
print("F3 INDEX-EVENT CLOSES - fade the 15:30 -> 16:00 move from the next 09:30 -> 10:30")
rus = pd.DatetimeIndex([pd.date_range(f'{y}-06-01', f'{y}-06-30', freq='W-FRI')[-1] for y in range(2014, 2026)]); rus = pd.DatetimeIndex([days[days <= r][-1] for r in rus])
fade = -np.sign(D.c - D.p1530) * (D.n_1030 - D.n_o) - .75
rep('quad-witching Fridays (S&P rebalance; Dec = NDX reconstitution)', fade[fade.index.isin(qw)], fade.index[fade.index.isin(qw)])
rep('Russell reconstitution day', fade[fade.index.isin(rus)], fade.index[fade.index.isin(rus)])
rep('reference: the same fade on all other days', fade[~fade.index.isin(qw.union(rus))], fade.index[~fade.index.isin(qw.union(rus))])
print("F4 TURN OF THE MONTH - long open -> close")
tom = []
for m, s in mon: tom += [s.iloc[-1]]
tom_idx = pd.DatetimeIndex(tom); pos = pd.Series(np.arange(len(days)), index=days)
first3 = pd.DatetimeIndex([days[pos[ld] + k] for ld in tom_idx for k in (1, 2, 3) if pos[ld] + k < len(days)])
oc = D.c - D.o - .75
rep('last trading day of the month', oc[oc.index.isin(tom_idx)], oc.index[oc.index.isin(tom_idx)])
rep('first 3 trading days of the month', oc[oc.index.isin(first3)], oc.index[oc.index.isin(first3)])
rep('reference: all other days', oc[~oc.index.isin(tom_idx.union(first3))], oc.index[~oc.index.isin(tom_idx.union(first3))])
print("F5 CTA TRIGGER - QQQ daily close crosses its SMA -> NQ open -> close in the cross direction, next 3 sessions")
Y = pd.read_pickle('/home/claude/data883/yf883_daily.pkl'); q = Y['QQQ'].Close.copy(); q.index = pd.to_datetime(q.index).tz_localize(None).normalize()
for L in (50, 100, 200):
    sma = q.rolling(L).mean(); ab = (q > sma).astype(int); cr = ab.diff(); ev = cr[cr != 0].dropna(); ev = ev[ev.index >= '2014-01-01']; pp, ii = [], []
    for d0, s in ev.items():
        nd = days[days > d0][:3]
        for d in nd: pp.append(np.sign(s) * (D.c[d] - D.o[d]) - .75); ii.append(d)
    rep(f'cross of the {L}-day SMA ({len(ev)} crosses)', pp, pd.DatetimeIndex(ii))
print("F6 FORCED DELEVERAGING / SHORT COVERING - QQQ close-to-close big days")
r = q.pct_change()
for thr, lab in ((-.03, '<= -3% day: continue SHORT'), (.03, '>= +3% day: continue LONG')):
    ev = r[(r <= thr) if thr < 0 else (r >= thr)]; ev = ev[ev.index >= '2014-01-01']; nd = [days[days > d][0] for d in ev.index if (days > d).any()]; nd = pd.DatetimeIndex(nd); s = np.sign(thr)
    rep(f'{lab}, next 09:30 -> 10:30', [s * (D.p1030[d] - D.o[d]) - .75 if d in D.index else np.nan for d in nd], nd)
    rep(f'{lab}, next 10:30 -> 16:00', [s * (D.c[d] - D.p1030[d]) - .75 if d in D.index else np.nan for d in nd], nd)
pd.DataFrame(OUT).to_csv('xs/report_887_summary.csv', index=False); D.to_pickle('/home/claude/data883/nq_daily887.pkl')
