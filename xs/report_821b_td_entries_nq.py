"""821 parts T2 (buy 9 / 13 inside a bull vector) and T3 (NQ intraday fade)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from lib821 import td
from vector_pine import run_state_machine
from report_707_learner_largecap import bars15
def vstate(df):
    q = df.reset_index(drop=True); reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q)))); return np.asarray(reg)
ERA = lambda y: np.select([y < 2018, y == 2018, y <= 2021, y <= 2023], ['pre', '2018', '19-21', '22-23'], '24-26')
print('=' * 30, 'T2 buy 9 / buy 13 inside a bull vector -> vector exit (54 large caps, 2bp)', '=' * 30)
L = pd.read_pickle('/home/claude/data808/lc_daily.pkl'); rows = []
def entries(B, tk, tf):
    c, h, l = B.close.values, B.high.values, B.low.values; reg = vstate(B); s9, b9, s13, b13 = td(c, h, l); n = len(c)
    nxt = np.full(n, -1); last = -1
    for i in range(n - 1, -1, -1):                                   # next bar index where the state is no longer bull
        if reg[i] != 1: last = i
        nxt[i] = last
    for i in np.where(reg == 1)[0]:
        j = nxt[i]
        if j <= i: continue
        rows.append((tk, tf, B.index[i], c[j] / c[i] - 1 - 2e-4, b9[i], b13[i]))
for tk, z in L.items():
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close']].dropna()
    if len(z) > 300: entries(z, tk, '1D')
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk not in L: continue
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]
    key = H.index.normalize() + pd.to_timedelta(np.where(H.index.time < pd.Timestamp('13:30').time(), 13.5, 16.0), unit='h')
    entries(H.groupby(key).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')), tk, '4h')
E = pd.DataFrame(rows, columns=['tk', 'tf', 't', 'ret', 'b9', 'b13']); E['era'] = ERA(E.t.dt.year); E = E[E.era != 'pre']; E['split'] = np.where(E.era == '19-21', 'train', 'test')
for tf in ('1D', '4h'):
    Z = E[E.tf == tf]
    for sg in ('b9', 'b13'):
        g = lambda m: Z[m].ret.mean(); res = {}
        for gname, m in [('ALL', Z.index == Z.index), ('train', Z.split == 'train'), ('test', Z.split == 'test')] + [(e, Z.era == e) for e in ('2018', '22-23', '24-26')]:
            res[gname] = (g(m & Z[sg]), g(m), (m & Z[sg]).sum())
        te = [e for e in ('2018', '22-23', '24-26') if res[e][0] > res[e][1]]
        ok = res['train'][0] > res['train'][1] and res['test'][0] > res['test'][1] and len(te) >= 2
        print(f"  {tf} {'buy 9 ' if sg == 'b9' else 'buy 13'} in bull: " + ' | '.join(f"{k} {v[0]:+.2%} vs any bull bar {v[1]:+.2%} (n {v[2]})" for k, v in res.items()) + f" -> {'BETTER' if ok else 'no'}")
print('\n' + '=' * 30, 'T3 NQ intraday: fade after a TD 9 / 13 (next hour, pts; 2 ATR fade before 1 ATR adverse)', '=' * 30)
b = pd.read_parquet('/tmp/claude-0/ml/nq5_real.parquet').sort_values('dt').drop_duplicates('dt').set_index('dt')
sc = (b.sym != b.sym.shift()).to_numpy(copy=True); sc[0] = False; gap = np.where(sc, b.open.values - b.close.shift().values, 0.0); adj = np.cumsum(gap[::-1])[::-1] - gap
for c_ in ('open', 'high', 'low', 'close'): b[c_] = b[c_] + adj
b5 = b[['open', 'high', 'low', 'close', 'day', 'rth']]
b15 = b5.resample('15min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last', day='first', rth='first')).dropna(subset=['close']); b15['rth'] = b15.rth.astype(bool)
for tf, B, HZ in (('5m', b5, 12), ('15m', b15, 4)):
    c, h, l = B.close.values, B.high.values, B.low.values; dayv = B.day.values; rth = B.rth.values.astype(bool); n = len(c)
    pc = np.r_[np.nan, c[:-1]]; trr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); trr[0] = h[0] - l[0]; atr = pd.Series(trr).ewm(alpha=1 / 14, adjust=False).mean().values
    s9, b9, s13, b13 = td(c, h, l); out = []
    sess_end = {}
    for i in np.where(rth)[0]: sess_end[dayv[i]] = i
    for nm, arr, d in (('sell 9', s9, -1), ('buy 9', b9, 1), ('sell 13', s13, -1), ('buy 13', b13, 1)):        # d = fade direction
        for i in np.where(arr & rth)[0]:
            j = i + HZ
            if j >= n or dayv[j] != dayv[i] or not rth[j]: continue
            fade = d * (c[j] - c[i]); up = c[i] + d * 2 * atr[i]; dn = c[i] - d * atr[i]; res = 0.0
            for k in range(i + 1, sess_end[dayv[i]] + 1):
                if (l[k] <= dn) if d > 0 else (h[k] >= dn): break
                if (h[k] >= up) if d > 0 else (l[k] <= up): res = 1.0; break
            out.append((nm, B.index[i], fade, res))
    O = pd.DataFrame(out, columns=['sig', 't', 'fade', 'run']); O['era'] = ERA(O.t.dt.year); O = O[O.era != 'pre']; O['split'] = np.where(O.era == '19-21', 'train', 'test')
    print(f"  --- {tf}")
    for sgn, g in O.groupby('sig', sort=False):
        res = {k: (g[m].fade.mean(), g[m].run.mean(), int(m.sum())) for k, m in [('train', g.split == 'train'), ('test', g.split == 'test')] + [(e, g.era == e) for e in ('2018', '22-23', '24-26')]}
        ok = all(res[k][0] > .75 and res[k][1] > 1 / 3 for k in ('train', 'test'))
        print(f"    {sgn:8s} " + ' | '.join(f"{k} fade {v[0]:+5.1f}pt run {v[1]:.1%} n{v[2]}" for k, v in res.items()) + f" -> {'TRADEABLE' if ok else 'no'}")
