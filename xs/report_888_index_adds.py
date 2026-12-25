"""888: S&P 500 additions among our names - phases, paired with the 15m vector (IDEOLOGY 888)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from clean877 import bars15c as bars15
EV = [('TSLA', '2020-11-16', '2020-12-21'), ('ENPH', '2020-12-30', '2021-01-07'), ('PENN', '2021-03-05', '2021-03-22'), ('PANW', '2023-06-02', '2023-06-20'), ('ABNB', '2023-09-01', '2023-09-18'),
      ('LULU', '2023-10-13', '2023-10-18'), ('UBER', '2023-12-01', '2023-12-18'), ('SMCI', '2024-03-01', '2024-03-18'), ('CRWD', '2024-06-07', '2024-06-24'), ('PLTR', '2024-09-06', '2024-09-23'),
      ('COIN', '2025-05-12', '2025-05-19'), ('APP', '2025-09-05', '2025-09-22'), ('HOOD', '2025-09-05', '2025-09-22'), ('CVNA', '2025-12-05', '2025-12-22')]
files = {f.split('/')[-1].split('_15m')[0]: f for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')}
rth = lambda H: H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]
SPY = rth(bars15(files['SPY'])); sd = SPY.index.normalize(); spy_c = SPY.groupby(sd).close.last(); spy_o = SPY.groupby(sd).open.first(); spy15 = SPY[SPY.index.time == pd.Timestamp('14:45').time()].close; spy15.index = spy15.index.normalize()
F = pd.read_pickle('/home/claude/data883/r885.pkl')['F']; A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; A = A[(A.book == 'lc') & (A.side == 1)].copy(); A['t'] = pd.to_datetime(A.t); A['day'] = A.t.dt.normalize(); A['net'] = A.pnl - .0002
rows, gate_rows = [], []
for tk, a, e in EV:
    if tk not in files: print(f"  {tk}: no 15m bars"); continue
    H = rth(bars15(files[tk])); d = H.index.normalize(); days = pd.DatetimeIndex(sorted(set(d))); a, e = pd.Timestamp(a), pd.Timestamp(e)
    if a < days[0] or e > days[-1]: print(f"  {tk}: outside the 15m data ({days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d})"); continue
    c = H.groupby(d).close.last(); o = H.groupby(d).open.first(); p15 = H[H.index.time == pd.Timestamp('14:45').time()].close; p15.index = p15.index.normalize()
    A1 = days[days > a][0]; Em1 = days[days < e][-1]; ix = list(days).index(Em1); E5 = days[min(ix + 6, len(days) - 1)]
    rel = lambda s1, s0, m1, m0: (s1 / s0 - 1) - (m1 / m0 - 1)
    r = dict(tk=tk, ann=a.date(), eff=e.date(), days_between=int(((days > A1) & (days <= Em1)).sum()),
             P0_gap=rel(o[A1], c[a], spy_o[A1], spy_c[a]), P0_day=rel(c[A1], o[A1], spy_c[A1], spy_o[A1]), P1_runup=rel(p15[Em1], c[A1], spy15[Em1], spy_c[A1]),
             P2_close=rel(c[Em1], p15[Em1], spy_c[Em1], spy15[Em1]), P3_after=rel(c[E5], c[Em1], spy_c[E5], spy_c[Em1]))
    f = F[(F.tk == tk) & (F.side == 1)]; p1 = f[(f.day > A1) & (f.day <= Em1)]; p3 = f[(f.day >= e) & (f.day <= E5)]; ot = f[~f.day.between(a - pd.Timedelta('30D'), E5 + pd.Timedelta('30D'))]
    g = A[A.tk == tk]; g1 = g[(g.day > A1) & (g.day <= Em1)]; g3 = g[(g.day >= e) & (g.day <= E5)]
    r.update(intra_P1_n=len(p1), intra_P1=p1.ret.mean(), intra_P3_n=len(p3), intra_P3=p3.ret.mean(), intra_other=ot.ret.mean(), vec_P1_n=len(g1), vec_P1=g1.net.mean(), vec_P3_n=len(g3), vec_P3=g3.net.mean(), vec_other=g[~g.day.between(a - pd.Timedelta('30D'), E5 + pd.Timedelta('30D'))].net.mean())
    rows.append(r); gate_rows.append((tk, A1, Em1, e, E5))
R = pd.DataFrame(rows); pd.set_option('display.width', 250)
fmt = {c: (lambda v: f"{v:+.1%}") for c in ['P0_gap', 'P0_day', 'P1_runup', 'P2_close', 'P3_after']}
print("PHASES, stock minus SPY (announcement after the close on 'ann'; funds buy at the close before 'eff'):")
print(R[['tk', 'ann', 'eff', 'days_between', 'P0_gap', 'P0_day', 'P1_runup', 'P2_close', 'P3_after']].to_string(index=False, formatters=fmt))
for c in ['P0_gap', 'P0_day', 'P1_runup', 'P2_close', 'P3_after']:
    v = R[c]; print(f"  {c:9s} mean {v.mean():+.2%} median {v.median():+.2%} positive {(v > 0).mean():.0%} (n {len(v)})")
print("\nPAIRED WITH THE 15m VECTOR (bull flips): intraday book (flat 16:00) and lc 15m/1h vector-exit flips, P1 vs P3 vs the name's other days")
for lab, n1, m1, n3, m3, mo in (('intraday 15m (flat 16:00)', 'intra_P1_n', 'intra_P1', 'intra_P3_n', 'intra_P3', 'intra_other'), ('lc 15m/1h vector exit', 'vec_P1_n', 'vec_P1', 'vec_P3_n', 'vec_P3', 'vec_other')):
    w1 = (R[m1] * R[n1]).sum() / R[n1].sum(); w3 = (R[m3] * R[n3]).sum() / R[n3].sum(); wo = R[mo].mean()
    print(f"  {lab:26s} P1 run-up: {int(R[n1].sum())} flips {w1:+.2%} | P3 after: {int(R[n3].sum())} flips {w3:+.2%} | the names' other days {wo:+.2%} | events where P1 > other: {(R[m1] > R[mo]).sum()}/{R[m1].notna().sum()}")
# gate on the intraday long-only book
ST = F[F.side == 1].copy().reset_index(drop=True); w = np.ones(len(ST))
for tk, A1, Em1, e, E5 in gate_rows:
    w[((ST.tk == tk) & (ST.day > A1) & (ST.day <= Em1)).values] = 1.5; w[((ST.tk == tk) & (ST.day >= e) & (ST.day <= E5)).values] = .5
for nm, ww in (('BASE', np.ones(len(ST))), ('index-add gate (P1 x1.5, P3 x0.5)', w)):
    p = ST.ret.values * ww; D = pd.Series(p).groupby(ST.day.values).sum(); D = D.reindex(pd.bdate_range(ST.day.min(), ST.day.max()), fill_value=0); eq = D.cumsum()
    print(f"  intraday long-only book {nm:36s} sum {100 * D.sum() / (len(D) / 252):+.1f}%/yr | Sharpe {D.mean() / D.std() * np.sqrt(252):.3f} | max DD {100 * (eq - eq.cummax()).min():+.1f}%")
# week after OPEX, stock basket
c_all = {}
for tk, f in files.items():
    if tk in ('SPY',): continue
    H = rth(bars15(f)); d = H.index.normalize(); c_all[tk] = pd.DataFrame({'o': H.groupby(d).open.first(), 'c': H.groupby(d).close.last()})
days = pd.DatetimeIndex(sorted(set().union(*[set(v.index) for v in c_all.values()]))); days = days[days >= '2018-01-01']
mon = pd.Series(days, index=days).groupby(days.to_period('M')); opex = []
for m, s in mon:
    fr = pd.date_range(m.start_time, m.end_time, freq='W-FRI')
    if len(fr) >= 3: cc = s[s <= fr[2]]; opex.append(cc.iloc[-1])
opex = pd.DatetimeIndex(opex); wk = pd.Series(days, index=days).groupby(days.to_period('W-FRI')); W = []
for p_, s in wk:
    if len(s) < 3: continue
    r_ = np.nanmean([v.c.get(s.iloc[-1], np.nan) / v.o.get(s.iloc[0], np.nan) - 1 for v in c_all.values()]); prev_fri = s.iloc[0] - pd.Timedelta(days=s.iloc[0].dayofweek + 3)
    W.append(dict(wk=s.iloc[0], r=r_, after=any((opex > prev_fri - pd.Timedelta('2D')) & (opex <= s.iloc[0] - pd.Timedelta('1D'))), yr=s.iloc[0].year))
W = pd.DataFrame(W); a_, o_ = W[W.after], W[~W.after]
print(f"\nWEEK AFTER OPEX, 55-name basket Mon open -> Fri close, 2018+: after-OPEX weeks {a_.r.mean():+.2%} (n {len(a_)}, up {(a_.r > 0).mean():.0%}) vs other weeks {o_.r.mean():+.2%} (n {len(o_)}) | by year: "
      + ' '.join(f"{y} {a_[a_.yr == y].r.mean() - o_[o_.yr == y].r.mean():+.1%}" for y in sorted(W.yr.unique())))
R.to_csv('xs/report_888_events.csv', index=False)
