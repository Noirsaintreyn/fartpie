"""986 (declared, descriptive): win rate of daily / weekly / monthly vector flips, vector exit only. python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
def load(path):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close', 'volume')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(subset=['open', 'high', 'low', 'close']); d = d[(d[['open', 'high', 'low', 'close']] > 0).all(axis=1)]; d['volume'] = d.volume.fillna(0)
    return d[~d.index.duplicated(keep='last')].loc[:'2026-12-31']
def tf(d, f):
    if f == 'D': return d
    key = d.index - pd.to_timedelta(d.index.weekday, unit='D') if f == 'W' else d.index.to_period('M').to_timestamp()
    return d.groupby(key).agg(M.AGG)
WARM = {'D': 60, 'W': 30, 'M': 20}
def trades(sym, uni, d):
    out = []
    for f in ('D', 'W', 'M'):
        X = tf(d, f)
        if len(X) < WARM[f] + 5: continue
        rg, lv, at, fl = M.vec(X); c, h, l = X.close.values, X.high.values, X.low.values
        for k, s in fl:
            if k < WARM[f]: continue
            nx = np.where(rg[k + 1:] != s)[0]
            if not len(nx): out.append(dict(uni=uni, sym=sym, tf=f, t=X.index[k], dir=s, open=True)); continue
            e = k + 1 + nx[0]
            pk = h[k + 1:e + 1].max() / c[k] - 1 if s == 1 else 1 - l[k + 1:e + 1].min() / c[k]
            out.append(dict(uni=uni, sym=sym, tf=f, t=X.index[k], yr=X.index[k].year, dir=s, open=False, ret=s * (c[e] / c[k] - 1), pk=pk, hold=e - k,
                            days=(X.index[e] - X.index[k]).days))
    return out
rows = []
for s in ('IDX_NDX', 'IDX_GSPC', 'IDX_DJI', 'IDX_RUT'): rows += trades(s, 'indexes', load(f'/home/claude/data983/raw/{s}_1d.json'))
for s in ('QQQ', 'SPY'): rows += trades(s, 'QQQ / SPY', load(f'/home/claude/data986/raw/{s}_1d.json'))
for tk in open('/home/claude/data980/names.txt').read().split():
    if tk not in ('SPY', 'QQQ', 'IWM', 'DIA'): rows += trades(tk, 'stocks (86)', load(f'/home/claude/data986/raw/{tk}_1d.json'))
F = pd.DataFrame(rows); pd.to_pickle(F, '/home/claude/fartpie/xs/s986.pkl'); C = F[~F.open]
TFN = {'D': 'daily', 'W': 'weekly', 'M': 'monthly'}
print("986 VECTOR FLIP WIN RATES (enter at the flip close, exit at the close that flips it back)")
for uni in ('indexes', 'QQQ / SPY', 'stocks (86)'):
    U = C[C.uni == uni]; print(f"\n=== {uni} ({U.t.min():%Y}-{U.t.max():%Y}) ===")
    for dr, dn in ((1, 'BULL flips (long)'), (-1, 'bear flips (short side)')):
        print(f"  {dn}")
        for f in ('D', 'W', 'M'):
            g = U[(U.tf == f) & (U.dir == dr)]; op = F[(F.uni == uni) & (F.tf == f) & (F.dir == dr) & F.open]
            if not len(g): continue
            print(f"    {TFN[f]:7s} n {len(g):5d} (+{len(op)} open): win {(g.ret > 0).mean():5.1%} | peak median {g.pk.median():6.1%} mean {g.pk.mean():6.1%} | return median {g.ret.median():+6.1%} mean {g.ret.mean():+6.1%} | "
                  f"peak >=10% {(g.pk >= .10).mean():4.0%} >=25% {(g.pk >= .25).mean():4.0%} >=50% {(g.pk >= .50).mean():4.0%} | hold median {g.days.median():4.0f} days")
print("\nBULL flips by split and era (win rate / mean return / n):")
def sp(y): return np.where((y >= 2019) & (y <= 2021), 'train 19-21', np.where((y == 2018) | (y >= 2022), 'test 18+22+', 'other'))
C = C.assign(split=sp(C.yr), era=pd.cut(C.yr, [1900, 1999, 2009, 2017, 2021, 2030], labels=['pre-2000', '2000-09', '2010-17', '2018-21', '2022-26']))
for uni in ('indexes', 'QQQ / SPY', 'stocks (86)'):
    for f in ('W', 'M'):
        g = C[(C.uni == uni) & (C.tf == f) & (C.dir == 1)]
        parts = [f"{k} {(q.ret > 0).mean():.0%} / {q.ret.mean():+.1%} / {len(q)}" for k, q in g.groupby('split') if k != 'other'] + [f"{k} {(q.ret > 0).mean():.0%} / {q.ret.mean():+.1%} / {len(q)}" for k, q in g.groupby('era', observed=True)]
        print(f"  {uni:12s} {TFN[f]:7s}: " + ' ; '.join(parts))
print("\nCurrent state (weekly / monthly), indexes and QQQ/SPY:")
for s, p in (('NDX', '/home/claude/data983/raw/IDX_NDX_1d.json'), ('S&P 500', '/home/claude/data983/raw/IDX_GSPC_1d.json'), ('QQQ', '/home/claude/data986/raw/QQQ_1d.json'), ('SPY', '/home/claude/data986/raw/SPY_1d.json')):
    d = load(p); line = []
    for f in ('W', 'M'):
        X = tf(d, f); rg, lv, at, fl = M.vec(X); k, sg = fl[-1]
        line.append(f"{TFN[f]} {'BULL' if rg[-1] == 1 else 'bear'} since {X.index[k]:%Y-%m-%d} ({X.close.iloc[-1] / X.close.values[k] - 1:+.1%} since the flip; flips at {lv[-1] - .35 * at[-1] if rg[-1] == 1 else lv[-1] + .35 * at[-1]:,.2f})")
    print(f"  {s}: " + ' | '.join(line))
