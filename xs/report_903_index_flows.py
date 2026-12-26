# 903: the 894 calendar-flow models (prop_live.model_trades) on QQQ and SPY's own 15m RTH vectors.
import sys; sys.path.insert(0, '/home/claude/wt_main'); sys.path.insert(0, '/home/claude/wt_main/xs'); sys.path.insert(0, '/home/claude/fartpie/xs')
import os; os.environ['PROP_DIR'] = '/tmp/prop903'
import pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
import prop_live as PL
from vector_pine import run_state_machine
from lib902 import tstat
COST = .0002
def rth15(f, src_tf):
    x = pd.read_parquet(f); x['t'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    x = x.drop_duplicates('t').set_index('t').sort_index(); m = x.index.hour * 60 + x.index.minute
    x = x[(m >= 570) & (m < 960)]
    if src_tf == '5m':
        k0 = pd.Series(x.index.normalize(), index=x.index, name='D0'); k1 = pd.Series((x.index.hour * 60 + x.index.minute - 570) // 15, index=x.index, name='B0'); g = x.groupby([k0, k1])
        y = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'), volume=('volume', 'sum'), n=('open', 'size')).reset_index()
        y['t'] = y.D0 + pd.to_timedelta(570 + 15 * y.B0, unit='min'); x = y[y.n == 3].set_index('t')[['open', 'high', 'low', 'close', 'volume']]
    full = x.groupby(x.index.normalize()).size(); keep = full[full >= 20].index          # drop half days / broken days from the calendar test
    x = x[x.index.normalize().isin(keep)]
    return x.reset_index()
CL = pd.read_pickle('/home/claude/data902/acwx_spy_close.pkl').dropna(); CL.index = pd.to_datetime(CL.index)
def mtd(d):
    x = CL[CL.index < pd.Timestamp(d)]; p0 = x[x.index < pd.Timestamp(d).replace(day=1)].iloc[-1]; p1 = x.iloc[-1]
    return float(p1.SPY / p0.SPY - 1), float((p1.SPY / p0.SPY - 1) - (p1.ACWX / p0.ACWX - 1))
OUT = {}
for name, f, tf in [('QQQ', '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/QQQ_5m_2018-01-01_2026-10-09.parquet', '5m'),
                    ('SPY', '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/SPY_15m_2018-01-01_2026-08-15.parquet', '15m')]:
    q = rth15(f, tf); reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q))))[0])
    days = sorted(set(q.t.dt.date)); dser = pd.Series(days, index=pd.to_datetime(days))
    lastd = set(dser.groupby(dser.index.to_period('M')).max()); first3 = set(dser.groupby(dser.index.to_period('M')).apply(lambda s: list(s)[:3]).sum())
    INFO = {}
    for d in days:
        inf = dict(ld=d in lastd, tom=d in first3, fix=PL.fix_minute(d))
        if inf['ld']:
            try: s, r = mtd(d); inf.update(pm_side=-int(np.sign(r)), am_side=-int(np.sign(s)))
            except Exception: inf.update(pm_side=0, am_side=0)
        INFO[d] = inf
    T = pd.DataFrame(PL.model_trades(q, reg, INFO.get)); T = T[T.exit.notna()].copy()
    T['ret'] = T.side * (T.exit / T.entry - 1) - COST; T['yr'] = pd.to_datetime(T.day).dt.year; T['h'] = np.where(T.yr.between(2019, 2021), 'train', 'test'); T['tk'] = name
    OUT[name] = T
    print(f'\n=== {name}: {len(q):,} 15m RTH bars, {len(T)} flow trades {T.day.min()}..{T.day.max()}')
    for (m, h), g in T.groupby(['model', 'h']):
        print(f'  {m:9s} {h:5s} n {len(g):3d}  mean {g.ret.mean():+.3%}  sum {g.ret.sum():+.2%}  win {(g.ret > 0).mean():.0%}  t {tstat(g.ret):.2f}')
    for (m, s), g in T.groupby(['model', 'side']):
        print(f'  {m:9s} {"long" if s > 0 else "short"} n {len(g):3d}  mean {g.ret.mean():+.3%}  train {g[g.h == "train"].ret.mean():+.3%} ({(g.h == "train").sum()})  test {g[g.h == "test"].ret.mean():+.3%} ({(g.h == "test").sum()})')
    print('  ALL by half:', {h: (len(g), f'{g.ret.mean():+.3%}', f'{g.ret.sum():+.2%}') for h, g in T.groupby('h')})
    print('  ALL by year (sum % / n):', ' '.join(f"{y}:{g.ret.sum():+.2%}/{len(g)}" for y, g in T.groupby('yr')))
    print('  worst trade', f'{T.ret.min():+.2%}', 'best', f'{T.ret.max():+.2%}', '| exits:', T.why.value_counts().to_dict())
# ---- line-up with the NQ trades (894)
L = pd.read_pickle('/home/claude/data833/r894.pkl')['LEGS3']
for m in ['MEPM-V15', 'MEAM-V15', 'TOM-V15']:
    nq = L[m]; nq = nq if isinstance(nq, pd.DataFrame) else pd.DataFrame(nq)
    nd = set(zip(pd.to_datetime(nq['day']).dt.date, nq['dir'] if 'dir' in nq else nq['side']))
    for name in ['QQQ', 'SPY']:
        t = OUT[name]; t = t[t.model == m]; td = set(zip(t.day, t.side))
        lim = max(t.day) if len(t) else None; ndl = {x for x in nd if lim and x[0] <= lim}
        print(f'{m} {name}: {len(td)} trades, NQ {len(ndl)} (same span), same day+side {len(td & ndl)}')
pd.to_pickle(OUT, '/home/claude/data902/r903.pkl')
