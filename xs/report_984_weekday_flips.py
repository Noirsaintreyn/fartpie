"""984 (declared): daily-vector flips by weekday of the flip bar; Wednesday vs Monday/Tuesday. python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
def load(path):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(subset=['open', 'high', 'low', 'close']); d = d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; d['volume'] = d.volume.fillna(0)
    return d[~d.index.duplicated(keep='last')].loc[:'2026-12-31']
def flips(sym, d, uni):
    rg, lv, at, fl = M.vec(d); c, h, l = d.close.values, d.high.values, d.low.values; pc = np.r_[np.nan, c[:-1]]
    atr = pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values
    wk = d.index - pd.to_timedelta(d.index.weekday, unit='D'); W = d.groupby(wk).agg(M.AGG); wrg, *_ = M.vec(W)
    wend = d.index.to_series().groupby(wk).max().reindex(W.index).values                     # last trading day of each week
    out = []
    for k, s in fl:
        if k < 60: continue
        nx = np.where(rg[k + 1:] != s)[0]
        if not len(nx): continue
        e = k + 1 + nx[0]; t = d.index[k]
        jc = np.searchsorted(wend, t.to_datetime64(), 'left') - 1                          # last week completed before the flip day
        if jc < 30: continue
        aligned = wrg[jc] == s
        wk_in = np.where((wend > t.to_datetime64()) & (wend <= d.index[e].to_datetime64()))[0]
        wflip = (not aligned) and bool(len(wk_in)) and bool((wrg[wk_in] == s).any())
        pk = (h[k + 1:e + 1].max() - c[k]) / atr[k] if s == 1 else (c[k] - l[k + 1:e + 1].min()) / atr[k]
        ret = s * (c[e] / c[k] - 1)
        out.append(dict(uni=uni, sym=sym, t=t, yr=t.year, dow=t.weekday(), dir=s, win=ret > 0, pk=pk, ret=ret, days=e - k, aligned=aligned, wflip=wflip,
                        trend=wflip or (aligned and pk >= 3), pk3=pk >= 3))
    return out
rows = []
for sym in ('IDX_NDX', 'IDX_GSPC', 'IDX_DJI', 'IDX_RUT'): rows += flips(sym, load(f'/home/claude/data983/raw/{sym}_1d.json'), 'index')
for tk in open('/home/claude/data980/names.txt').read().split():
    if tk in ('SPY', 'QQQ', 'IWM', 'DIA'): continue
    try: rows += flips(tk, load(f'/home/claude/data980/raw/{tk}_1d.json'), 'stocks')
    except Exception as ex: print('skip', tk, ex)
F = pd.DataFrame(rows); pd.to_pickle(F, '/home/claude/fartpie/xs/s984.pkl')
DN = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri']
def split(y): return np.where((y >= 2019) & (y <= 2021), 'train 19-21', np.where((y == 2018) | (y >= 2022), 'test 18+22+', 'other'))
F['split'] = split(F.yr)
def row(g): return f"n {len(g):5d}  win {g.win.mean():5.1%}  peak {g.pk.median():4.2f} ATR (mean {g.pk.mean():4.2f})  ret {g.ret.mean():+6.2%}  trend {g.trend.mean():5.1%}  wkflip {g.wflip.mean():5.1%}  3ATR {g.pk3.mean():5.1%}  days {g.days.median():3.0f}"
print("984 DAILY-VECTOR FLIPS BY WEEKDAY OF THE FLIP BAR (enter at the flip close, exit at the close that flips it back; both directions)")
for uni, U in F.groupby('uni'):
    print(f"\n=== {uni.upper()} ({U.sym.nunique()} symbols, {U.t.min():%Y}-{U.t.max():%Y}) ===")
    for sp in ('all', 'train 19-21', 'test 18+22+'):
        G = U if sp == 'all' else U[U.split == sp]; print(f"  [{sp}]")
        for dw in range(5): print(f"    {DN[dw]}  " + row(G[G.dow == dw]))
    print("  by direction (all years):")
    for s, G in U.groupby('dir'):
        print(f"    {'bull flips' if s == 1 else 'bear flips (SQQQ-long side on NDX)'}: " + ' | '.join(f"{DN[dw]} win {G[G.dow == dw].win.mean():.0%} pk {G[G.dow == dw].pk.median():.2f} trend {G[G.dow == dw].trend.mean():.0%} (n {len(G[G.dow == dw])})" for dw in range(5)))
    eras = [(1970, 1999, 'pre-2000'), (2000, 2009, '2000-09'), (2010, 2017, '2010-17'), (2018, 2019, '18-19'), (2020, 2021, '20-21'), (2022, 2022, '22'), (2023, 2024, '23-24'), (2025, 2026, '25-26')]
    print("  by era (win rate Mon / Tue / Wed / Thu / Fri; Wed beats Mon AND Tue?):")
    for a, b, nm in eras:
        G = U[(U.yr >= a) & (U.yr <= b)]
        if len(G) < 50: continue
        w = [G[G.dow == dw].win.mean() for dw in range(5)]; print(f"    {nm:8s} n {len(G):5d}: " + ' / '.join(f"{x:.0%}" for x in w) + f"   {'YES' if w[2] > w[0] and w[2] > w[1] else 'no'}")
    # permutation within year
    rng = np.random.default_rng(984); dw_ = U.dow.values; wn = U.win.values.astype(float); yrs = U.yr.values
    def stat(dv): return wn[dv == 2].mean() - (wn[dv == 0].mean() + wn[dv == 1].mean()) / 2
    obs = stat(dw_); null = []
    idx_by_yr = [np.flatnonzero(yrs == y) for y in np.unique(yrs)]
    for _ in range(2000):
        dv = dw_.copy()
        for ix in idx_by_yr: dv[ix] = rng.permutation(dv[ix])
        null.append(stat(dv))
    null = np.array(null); print(f"  permutation (weekday labels shuffled within year): Wed minus mean(Mon,Tue) win rate {obs:+.1%}, p(one-sided) {(null >= obs).mean():.3f}")
    trs = U[U.split == 'train 19-21']; tes = U[U.split == 'test 18+22+']
    ok = all(g[g.dow == 2].win.mean() > g[g.dow == 0].win.mean() and g[g.dow == 2].win.mean() > g[g.dow == 1].win.mean() for g in (trs, tes))
    okt = U[U.dow == 2].trend.mean() > max(U[U.dow == 0].trend.mean(), U[U.dow == 1].trend.mean())
    print(f"  Wed beats Mon and Tue on win in train AND test: {'YES' if ok else 'NO'}; on trend-start overall: {'YES' if okt else 'NO'}")
