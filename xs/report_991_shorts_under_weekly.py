"""991 (declared): short LTF vector bear flips split by the weekly vector state (last completed week). NQ 15m/1h/4h/D + index daily. python -I."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
import report_954_htf_rej_ltf as M
def trades(B, W, cost_fn, lab, uni):
    rg, lv, at, fl = M.vec(B); c, h, l = B.close.values, B.high.values, B.low.values
    wrg, *_ = M.vec(W); wk_start = W.index
    # week key for each LTF bar: futures-week start (Monday) of the bar's trading day
    bday = B.index if uni == 'idx' else (B.index + pd.Timedelta(hours=6)).normalize()
    bkey = bday.normalize() - pd.to_timedelta(bday.weekday, unit='D')
    wpos = np.searchsorted(wk_start.values, bkey.values) - 1                 # previous (completed) week
    out = []
    for k, s in fl:
        if k < 60 or s != -1 or not np.isfinite(at[k]): continue
        nx = np.where(rg[k + 1:] != -1)[0]
        if not len(nx): continue
        e = k + 1 + nx[0]; wp = wpos[k]
        if wp < 30: continue
        ws = int(wrg[wp]); entry, ex = c[k], c[e]; cst = cost_fn(entry)
        ret = (entry - ex) / entry - cst; pk = (entry - l[k + 1:e + 1].min()) / entry
        out.append(dict(uni=lab, t=B.index[k], yr=B.index[k].year, wk='bear' if ws == -1 else 'bull', ret=ret, pts=entry - ex, pk=pk, pk_atr=pk * entry / at[k], hold=e - k))
    return out
# ---------------- NQ ----------------
Nq = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').set_index('dt')[['open', 'high', 'low', 'close', 'volume']]
tod = Nq.index.hour * 60 + Nq.index.minute; Nq = Nq[(tod < 1020) | (tod >= 1080)]
fday = (Nq.index + pd.Timedelta(hours=6)).normalize()
def nq_bars(mins):
    since = ((Nq.index.hour * 60 + Nq.index.minute) - 1080) % 1440
    key = fday + pd.to_timedelta((since // mins) * mins, unit='m')
    return Nq.groupby(key).agg(M.AGG)
D = Nq.groupby(fday).agg(M.AGG); W = D.groupby(D.index - pd.to_timedelta(D.index.weekday, unit='D')).agg(M.AGG)
rows = []
for lab, B in (('NQ 15m', nq_bars(15)), ('NQ 1h', nq_bars(60)), ('NQ 4h', nq_bars(240))):
    # the key index is futures-day + offset; convert to a real timestamp for the week mapping: futures day 00:00 + offset - 6h
    B.index = B.index - pd.Timedelta(hours=6); rows += trades(B, W, lambda p: 1.0 / p, lab, 'nq')
Dd = D.copy(); Dd.index = Dd.index - pd.Timedelta(hours=6); rows += trades(Dd, W, lambda p: 1.0 / p, 'NQ daily', 'nq')
# ---------------- index daily ----------------
def load(path):
    r = json.load(open(path))['chart']['result'][0]; q = r['indicators']['quote'][0]
    d = pd.DataFrame({k: q[k] for k in ('open', 'high', 'low', 'close')}, index=pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize())
    d = d.dropna(); d = d[(d > 0).all(axis=1)]; d['volume'] = 0.0; return d[~d.index.duplicated(keep='last')].loc[:'2026-12-31']
for lab, p in (('NDX daily', '/home/claude/data983/raw/IDX_NDX_1d.json'), ('S&P daily', '/home/claude/data983/raw/IDX_GSPC_1d.json'), ('QQQ daily', '/home/claude/data986/raw/QQQ_1d.json')):
    d = load(p); Wk = d.groupby(d.index - pd.to_timedelta(d.index.weekday, unit='D')).agg(M.AGG); rows += trades(d, Wk, lambda p: .0002, lab, 'idx')
F = pd.DataFrame(rows); F['split'] = np.where((F.yr >= 2019) & (F.yr <= 2021), 'train', np.where((F.yr == 2018) | (F.yr >= 2022), 'test', 'other'))
F['era'] = pd.cut(F.yr, [1900, 1999, 2009, 2017, 2030], labels=['pre-2000', '2000-09', '2010-17', '2018-26'])
def row(g): return f"n {len(g):5d} win {(g.ret > 0).mean():4.0%} peak {g.pk.median():5.2%} ({g.pk_atr.median():.2f} ATR) mean {g.ret.mean():+6.2%} median {g.ret.median():+6.2%} hold {g.hold.median():3.0f} bars"
print("991 SHORT LTF VECTOR BEAR FLIPS (short at the flip close, cover at the flip-back close), split by the weekly vector (last completed week)")
verdict = {}
for u, U in F.groupby('uni', sort=False):
    print(f"\n=== {u} ({U.t.min():%Y}-{U.t.max():%Y}) ===")
    for wk in ('bear', 'bull'):
        g = U[U.wk == wk]; print(f"  weekly {wk:4s}: {row(g)}")
    ok = True
    for sp in ('train', 'test'):
        b, u_ = U[(U.split == sp) & (U.wk == 'bear')], U[(U.split == sp) & (U.wk == 'bull')]
        good = b.ret.mean() > 0 and b.ret.mean() > u_.ret.mean(); ok &= good
        print(f"    {sp:5s}: under weekly bear {b.ret.mean():+.2%} (win {(b.ret > 0).mean():.0%}, n {len(b)}) vs weekly bull {u_.ret.mean():+.2%} (win {(u_.ret > 0).mean():.0%}, n {len(u_)}) {'OK' if good else 'no'}")
    print("    eras (weekly bear, mean / win / n): " + ' ; '.join(f"{e} {g.ret.mean():+.2%} / {(g.ret > 0).mean():.0%} / {len(g)}" for e, g in U[U.wk == 'bear'].groupby('era', observed=True)))
    verdict[u] = ok
    if u.startswith('NQ'):
        b = U[U.wk == 'bear']; print(f"    NQ points per short under weekly bear: mean {b.pts.mean() - 1:+.1f} pts after 1 pt cost (median {b.pts.median() - 1:+.1f})")
nq_pass = sum(verdict[k] for k in verdict if k.startswith('NQ')); ndx = F[(F.uni == 'NDX daily') & (F.wk == 'bear')].groupby('era', observed=True).ret.mean()
print(f"\nPASS per LTF: {verdict}\nNQ LTFs passing: {nq_pass} of 4; NDX daily eras positive under weekly bear: {(ndx > 0).sum()} of {len(ndx)} -> MODEL {'YES' if nq_pass >= 2 and (ndx > 0).sum() >= 3 else 'NO'}")
F.to_pickle('/home/claude/fartpie/xs/s991.pkl')
