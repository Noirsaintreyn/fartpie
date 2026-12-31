"""943g (declared in IDEOLOGY before results): SPY weekly vector regime (last completed week) as the side selector. Reads events943f.pkl. Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
import report_943_remodel as R9
E = pd.read_pickle('/home/claude/data938/events943f.pkl'); TFS = ['15m', '1h', '4h', 'D']
b = pd.read_parquet(R9.LSE + 'SPY_15m_2018-01-01_2026-08-15.parquet'); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0); m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]
D = b.groupby(b.index.normalize()).agg(R9.AGG); W = D.resample('W-FRI').agg(R9.AGG).dropna(subset=['close']); wr = pd.Series(np.asarray(run_state_machine(W)[0]), index=W.index)
def last_week(day):     # regime of the last weekly bar that ended before this day's week began
    k = wr.index.searchsorted(day - pd.Timedelta(days=day.weekday())) - 1; return wr.iat[k] if k >= 0 else np.nan
days = E.t.dt.normalize(); lw = {d: last_week(d) for d in days.unique()}; E['MKT_W'] = days.map(lw); E.loc[days > wr.index[-1] + pd.Timedelta(days=7), 'MKT_W'] = np.nan
E['AGREE_W'] = E.side * E.MKT_W
print(f"943g: SPY weekly vector regime (last completed week) as the side selector. {E.MKT_W.notna().sum():,} flips with a regime. Weeks bull {(wr == 1).mean():.0%}.")
print('SPY weekly regime by year (share of weeks bull): ' + ', '.join(f"{y} {g.eq(1).mean():.0%}" for y, g in wr.groupby(wr.index.year)))
print('\ncells: n / win / R / XR (XR = R minus the noise twin at the same geometry; the noise has no drift)')
ok = []
for tf in TFS:
    G = E[(E.tf == tf) & E.AGREE_W.notna()]; a, d = G[G.AGREE_W > 0], G[G.AGREE_W < 0]; good = True; hv = []
    for hf in ('train', 'test'):
        x, y = a[a.half == hf], d[d.half == hf]; good &= (x.R.mean() > y.R.mean()) and (x.XR.mean() > y.XR.mean())
        hv.append(f"{hf}: agree {len(x)}/{x.WIN.mean():.0%}/{x.R.mean():+.2f}/{x.XR.mean():+.2f} vs against {len(y)}/{y.WIN.mean():.0%}/{y.R.mean():+.2f}/{y.XR.mean():+.2f}")
    ne = 0; es = []
    for e, g in G.groupby('era'):
        x, y = g[g.AGREE_W > 0], g[g.AGREE_W < 0]
        if min(len(x), len(y)) < 15: es.append(f"{e} n/a"); continue
        q = (x.R.mean() > y.R.mean()) and (x.XR.mean() > y.XR.mean()); ne += q; es.append(f"{e} {x.WIN.mean():.0%}/{x.R.mean():+.2f}R vs {y.WIN.mean():.0%}/{y.R.mean():+.2f}R")
    p = good and ne >= 4; ok += [tf] if p else []
    print(f"  {tf:3s} " + ' || '.join(hv) + f"\n        eras {ne}: " + ' ; '.join(es) + f" -> {'OK' if p else 'no'}")
    for sd in (1, -1):
        g = G[G.side == sd]; s_ = []
        for k, lab in ((1, 'SPY weekly bull'), (-1, 'SPY weekly bear')):
            q = g[g.MKT_W == k]; s_.append(f"{lab}: {len(q)}/{q.WIN.mean():.0%}/{q.R.mean():+.2f}R/XR {q.XR.mean():+.2f}")
        print(f"        {'long ' if sd == 1 else 'short'}: " + ' | '.join(s_))
print(f"  PASS: {len(ok)}/4 ({', '.join(ok) or 'none'}) -> {'PASS' if len(ok) >= 3 else 'FAIL'}")
E.to_pickle('/home/claude/data938/events943g.pkl')
