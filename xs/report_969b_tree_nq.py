"""969b (declared in IDEOLOGY before results): the tree's tiers as a gate on NQ 15m bull flips, with the prop book's intraday exits."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M, report_957_stock_5m as S, build_966_967 as BD
x = pd.read_parquet('/home/claude/nqdrive/nq5_drive_et.parquet'); x = x.set_index(pd.to_datetime(x.dt)).drop(columns='dt').sort_index(); x = x[~x.index.duplicated()]
mm = x.index.hour * 60 + x.index.minute; L5 = x[(mm >= 570) & (mm < 960) & (x.index.dayofweek < 5)].astype(float); L15 = S.agg(L5, 15)
R = pd.DataFrame(BD.run_ltf(L5, L15, 'NQ', '15m', False)); print(f"969b TREE ON NQ: {len(R):,} NQ 15m bull flips {R.t.min():%Y-%m-%d} to {R.t.max():%Y-%m-%d}")
rg, lv, at, _ = M.vec(L15); c15 = L15.close.values; idx = L15.index; day = idx.normalize()
X4 = M.htf_frames(L5, ('4h',))['4h']; r4, l4, a4, _ = M.vec(X4); p4 = np.searchsorted(X4.index.values, idx.values, side='right') - 2; pp = np.clip(p4, 0, None)
ln4 = np.where((p4 >= 0) & (r4[pp] == 1), l4[pp] - .35 * a4[pp], np.nan)
D = M.htf_frames(L5, ('D',))['D']; pc = D.close.shift(); tr = pd.concat([D.high - D.low, (D.high - pc).abs(), (D.low - pc).abs()], axis=1).max(axis=1); datr = tr.rolling(14).mean().shift(1)   # prior-day ATR14
pos = {t: i for i, t in enumerate(idx)}; lastbar = pd.Series(np.arange(len(idx)), index=idx).groupby(day).max()
e1, e2 = [], []
for t in R.t:
    j = pos[t]; end = lastbar[day[j]]; k1 = next((k for k in range(j + 1, end + 1) if rg[k] != 1), end); e1.append(c15[k1])
    k2 = next((k for k in range(j + 1, end + 1) if np.isfinite(ln4[k]) and c15[k] < ln4[k]), end) if np.isfinite(ln4[j]) else k1; e2.append(c15[k2])
R['pts_E1'] = np.array(e1) - R.c - .5; R['pts_E2'] = np.array(e2) - R.c - .5; R['atr'] = datr.reindex(R.t.dt.normalize()).values
R['pts_X1'] = R.c * R.ret_X1 - .5          # reference: overnight hold to the 4h exit (not prop-legal)
for e in ('E1', 'E2', 'X1'): R[f'r_{e}'] = R[f'pts_{e}'] / R.atr
mins = R.t.dt.hour * 60 + R.t.dt.minute; R = R[(mins >= 570) & (mins <= 930) & R.atr.notna()].copy()           # bar start 09:30..15:30 = closes 09:45..15:45
R['yr'] = R.t.dt.year; R['half'] = np.where(R.yr.between(2019, 2021), 'train', 'test'); R['era'] = pd.cut(R.yr, [2013, 2017, 2019, 2021, 2022, 2024, 2026], labels=['14-17', '18-19', '20-21', '22', '23-24', '25-26'])
R['A'] = (R.rg_W == 1) & (R.rg_D == -1) & (R.rg_4h == 1) & (R.rg_1h == 1); R['B'] = (R.dl_4h > .34) & (R.since_D > 3.38) & (R.since_D <= 4.48); R['TREE'] = R.A | R.B
# calendar-flow days (last trading day; first 3 trading days of the month)
dd = pd.Series(D.index); g = dd.groupby(dd.dt.to_period('M')); cal = set(g.max()) | set(dd[g.cumcount() < 3])
R['calday'] = R.t.dt.normalize().isin(cal)
# one position at a time per day
def one_pos(df, ex):
    keep, busy = [], pd.Timestamp('1900-01-01')
    for i, r in df.sort_values('t').iterrows():
        if r.t >= busy: keep.append(i); busy = r.t + pd.Timedelta(minutes=15 * max(1, 1))
    return df.loc[keep]
def st(g, e):
    if len(g) == 0: return 'n 0'
    return f"n {len(g):5d} win {(g[f'pts_{e}'] > 0).mean():4.0%} pts/trade {g[f'pts_{e}'].mean():+7.1f} median {g[f'pts_{e}'].median():+6.1f} worst5% {g[f'pts_{e}'].quantile(.05):+7.1f} pts/ATR {g[f'r_{e}'].mean():+.3f}"
print(f"  entries closing 09:45-15:45: all 15m bull flips {len(R):,}; tree-gated {R.TREE.sum():,} (tier A {R.A.sum()}, tier B {(R.B & ~R.A).sum()}); share on calendar-flow days {R[R.TREE].calday.mean():.0%} (all flips {R.calday.mean():.0%})")
ok_all = True
for e in ('E1', 'E2'):
    print(f"\n== exit {e} ({'15m flip-back or 16:00' if e == 'E1' else 'first 15m close below the 4h line, or 16:00'}), points per NQ contract after 0.5 pt cost")
    for h in ('train', 'test'):
        g = R[R.half == h]; print(f"  {h:5s} TREE    {st(g[g.TREE], e)}\n  {h:5s} tier A  {st(g[g.A], e)}\n  {h:5s} tier B  {st(g[g.B & ~g.A], e)}\n  {h:5s} all 15m {st(g, 'E1')}  (baseline, exit E1)")
    halves = all(((R[(R.half == h) & R.TREE][f'pts_{e}'] > 0).mean() > (R[R.half == h].pts_E1 > 0).mean()) and R[(R.half == h) & R.TREE][f'pts_{e}'].mean() > R[R.half == h].pts_E1.mean()
                 and R[(R.half == h) & R.TREE][f'r_{e}'].mean() > R[R.half == h].r_E1.mean() and R[(R.half == h) & R.TREE][f'pts_{e}'].mean() > 0 for h in ('train', 'test'))
    ne = 0; es = []
    for er, g in R.groupby('era', observed=True):
        a = g[g.TREE]; q = len(a) >= 20 and (a[f'pts_{e}'] > 0).mean() > (g.pts_E1 > 0).mean() and a[f'pts_{e}'].mean() > g.pts_E1.mean() and a[f'r_{e}'].mean() > g.r_E1.mean(); ne += q
        es.append(f"{er} n{len(a)} {(a[f'pts_{e}'] > 0).mean():.0%}/{a[f'pts_{e}'].mean():+.1f} vs {(g.pts_E1 > 0).mean():.0%}/{g.pts_E1.mean():+.1f}{'*' if q else ''}")
    v = halves and ne >= 4; ok_all &= v
    print(f"  eras (win/pts TREE vs all 15m): " + ' ; '.join(es) + f" -> {'PASS' if v else 'fail'} ({ne}/6)")
    t = R[R.TREE]; print(f"  per year (TREE): " + ' ; '.join(f"{y} n{len(g)} {g[f'pts_{e}'].sum():+.0f}pts" for y, g in t.groupby('yr')))
    nw = t[~t.calday]; print(f"  NEW trades for the book (not on calendar-flow days): {len(nw)} of {len(t)} ({len(nw) / len(t):.0%}), {len(nw) / t.yr.nunique():.0f}/yr: test {st(nw[nw.half == 'test'], e)}")
    first = t.sort_values('t').groupby(t.t.dt.normalize()).head(1); print(f"  first tree entry per day only: train {st(first[first.half == 'train'], e)} | test {st(first[first.half == 'test'], e)}")
print(f"\n  reference, NOT prop-legal (overnight hold to the 4h exit), TREE: train {st(R[(R.half == 'train') & R.TREE], 'X1')} | test {st(R[(R.half == 'test') & R.TREE], 'X1')}")
print(f"\nVERDICT: {'PASS' if ok_all else 'see per-exit verdicts'}")
R.to_pickle('/home/claude/data938/s969b.pkl')
