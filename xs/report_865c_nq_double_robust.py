"""865c: robustness of the NQ DOUBLE flip (vector flip + 200 MA cross together): per-era counts / medians, trimmed means, window 0-5 bars, MA length, EMA, excursions."""
exec(open('xs/report_865b_nq_ma200.py').read().split("rows = []")[0])
hi_, lo_ = q.high.values, q.low.values
def trades(L, win, kind='sma'):
    ma = pd.Series(c).rolling(L).mean().values if kind == 'sma' else pd.Series(c).ewm(span=L, adjust=False).mean().values
    out = []
    for i in range(max(L, 201), len(q)):
        s = 1 if (reg[i] == 1 and reg[i - 1] != 1) else -1 if (reg[i] == -1 and reg[i - 1] != -1) else 0
        if not s or last[i] or q.roll.iat[i]: continue
        j = i + 1
        while j < len(q) and reg[j] == reg[i] and not last[j] and day[j] == day[i]: j += 1
        if j >= len(q) or day[j] != day[i]: continue
        x = s * (c - ma)
        if x[i] <= 0: st = 'AGAINST'
        else:
            cr = np.where((x[1:i + 1] > 0) & (x[:i] <= 0))[0]; k = cr[-1] + 1 if len(cr) else -999; st = 'DOUBLE' if i - k <= win else 'WITH'
        mae = (c[i] - lo_[i + 1:j + 1].min()) if s == 1 else (hi_[i + 1:j + 1].max() - c[i]); mfe = (hi_[i + 1:j + 1].max() - c[i]) if s == 1 else (c[i] - lo_[i + 1:j + 1].min())
        out.append(dict(t=q.index[i], side=s, st=st, pts=s * (c[j] - c[i]) - .75, mae=mae, mfe=mfe, bars=j - i))
    T = pd.DataFrame(out); T['yr'] = T.t.dt.year; T['era'] = np.select([T.yr <= 2017, T.yr <= 2019, T.yr == 2020, T.yr == 2021, T.yr == 2022, T.yr <= 2024], ['14-17', '18-19', '2020', '2021', '2022', '23-24'], '25-26'); return T
T = trades(200, 2); D = T[T.st == 'DOUBLE']
print("DOUBLE (200 SMA, window 2) per era: " + ' | '.join(f"{e} n {len(g)} mean {g.pts.mean():+.1f} median {g.pts.median():+.1f} win {(g.pts > 0).mean():.0%}" for e, g in D.groupby('era')))
print(f"  per year: " + ' '.join(f"{y} {g.pts.mean():+.0f}(n{len(g)})" for y, g in D.groupby('yr')))
tr = D.pts.clip(D.pts.quantile(.01), D.pts.quantile(.99)); x22 = D[D.yr != 2022]
print(f"  all {D.pts.mean():+.2f} | trimmed 1/99 {tr.mean():+.2f} | without 2022 {x22.pts.mean():+.2f} | top 5 trades {D.pts.nlargest(5).round(0).tolist()} | share of total from the top 10 trades {D.pts.nlargest(10).sum() / D.pts.sum():.0%}")
print(f"  excursions: median adverse {D.mae.median():.1f} pts (90th {D.mae.quantile(.9):.1f}), median favourable {D.mfe.median():.1f}, median bars held {D.bars.median():.0f} | other states: adverse {T[T.st != 'DOUBLE'].mae.median():.1f}, favourable {T[T.st != 'DOUBLE'].mfe.median():.1f}")
print("\nwindow (bars since the 200 SMA cross, inclusive) -> DOUBLE mean pts (n) | rest:")
for w in (0, 1, 2, 3, 5, 8):
    Tw = trades(200, w); d = Tw[Tw.st == 'DOUBLE']; r = Tw[Tw.st != 'DOUBLE']
    print(f"   {w}: {d.pts.mean():+.2f} (n {len(d)}, 2014-21 {d[d.yr <= 2021].pts.mean():+.1f} / 2022-26 {d[d.yr >= 2022].pts.mean():+.1f}) | rest {r.pts.mean():+.2f}")
print("\nMA length / type (window 2) -> DOUBLE mean pts (n) | WITH | AGAINST:")
for L, kind in ((20, 'sma'), (50, 'sma'), (100, 'sma'), (200, 'sma'), (300, 'sma'), (200, 'ema')):
    Tl = trades(L, 2, kind); g = Tl.groupby('st').pts
    print(f"   {kind.upper()} {L:3d}: DOUBLE {g.mean().get('DOUBLE', np.nan):+.2f} (n {g.size().get('DOUBLE', 0)}, 2022-26 {Tl[(Tl.st == 'DOUBLE') & (Tl.yr >= 2022)].pts.mean():+.1f}) | WITH {g.mean().get('WITH', np.nan):+.2f} | AGAINST {g.mean().get('AGAINST', np.nan):+.2f}")
T.to_pickle('/home/claude/data833/r865_nq.pkl')
