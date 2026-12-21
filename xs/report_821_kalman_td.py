"""821 parts K1, K2, T1, T2 (IDEOLOGY 821)."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from lib821 import td, kalman_trend
from vector_pine import run_state_machine
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
def vstate(df):
    q = df.reset_index(drop=True); reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=np.arange(len(q)))); return np.asarray(reg)
ERA7 = [('00-07', 2000, 2007), ('08-09', 2008, 2009), ('10-17', 2010, 2017), ('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
def longonly(close, up, cost=2e-4):
    r = pd.Series(close).pct_change().fillna(0).values; pos = np.r_[0, up[:-1]].astype(float)          # in at the signal close -> earn from the next bar
    sw = np.abs(np.diff(np.r_[0, pos])); return r * pos - sw * cost, pos
def stats(ret, idx):
    s = pd.Series(ret, index=idx); eq = (1 + s).cumprod(); yrs = len(s) / 252
    return dict(cagr=eq.iloc[-1] ** (1 / yrs) - 1, sh=s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0, dd=(eq / eq.cummax() - 1).min())
# ======================= K1
print('=' * 30, 'K1 Kalman trend vs daily vector, long-only (2bp a switch)', '=' * 30)
PX = pd.read_pickle('/home/claude/data805/px805.pkl')
for tk in ('SPY', 'QQQ'):
    d = PX[tk].rename(columns=str.lower); d = d[d.index >= '1999-01-01'].dropna(subset=['close'])
    kal = kalman_trend(d.close.values) > 0; vec = vstate(d) == 1; st0 = d.index >= '2000-01-01'
    for nm, up in (('buy & hold', np.ones(len(d), bool)), ('daily vector', vec), ('Kalman trend', kal)):
        r, pos = longonly(d.close.values, up); r, idx = r[st0], d.index[st0]; S = stats(r, idx); sw = np.abs(np.diff(pos[st0])).sum() / (len(idx) / 252) / 2
        eras = ' '.join(f"{e} {stats(r[(idx.year >= a) & (idx.year <= b)], idx[(idx.year >= a) & (idx.year <= b)])['sh']:+.2f}" for e, a, b in ERA7)
        print(f"  {tk} {nm:13s} CAGR {S['cagr']:+6.1%} Sh {S['sh']:.2f} DD {S['dd']:6.1%} round trips/yr {sw:4.1f} | Sharpe by era: {eras}")
L = pd.read_pickle('/home/claude/data808/lc_daily.pkl'); rows = []; KUP = {}
for tk, z in L.items():
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close']].dropna()
    if len(z) < 500: continue
    k = kalman_trend(z.close.values) > 0; v = vstate(z) == 1; KUP[tk] = pd.Series(k, index=z.index)
    for nm, up in (('vector', v), ('kalman', k), ('hold', np.ones(len(z), bool))):
        r, pos = longonly(z.close.values, up); s = stats(r, z.index); rows.append(dict(tk=tk, m=nm, **s, rt=np.abs(np.diff(pos)).sum() / (len(z) / 252) / 2))
R = pd.DataFrame(rows).pivot_table(index='tk', columns='m', values=['sh', 'dd', 'rt'])
print(f"  54 large caps (2017 on), medians: Sharpe vector {R.sh.vector.median():.2f} / Kalman {R.sh.kalman.median():.2f} / hold {R.sh.hold.median():.2f}; max DD vector {R.dd.vector.median():.1%} / Kalman {R.dd.kalman.median():.1%};"
      f" round trips a year vector {R.rt.vector.median():.1f} / Kalman {R.rt.kalman.median():.1f}; Kalman Sharpe > vector in {(R.sh.kalman > R.sh.vector).sum()} of {len(R)} names")
# ======================= the book (813 machinery)
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(X, skip=None):
    Y = X if skip is None else X[~skip]; Y = Y.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0
    for e, x, r, tk in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / 6); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t, h in hist if t < t0]; win = [h for t, h in hist if t >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k in op): continue
        op.append((x, tk)); pend.append((x, r)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / 6
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n): c = mstats(r); return f"  {nm:34s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(C); print('\n' + '=' * 30, 'K2 / T1 on the live large-cap book', '=' * 30); print(fmt('BASE (live rules, vector exit)', base, nb))
# K2 gate
kd = []
for tk, e in zip(C.tk, C.entry):
    s = KUP.get(tk); kd.append(np.nan if s is None else (s[s.index < pd.Timestamp(e).normalize()].iloc[-1] if (s.index < pd.Timestamp(e).normalize()).any() else np.nan))
C['KUP'] = kd; print(f"  flips with the daily Kalman trend down: {(C.KUP == 0).mean():.0%}")
r, n = book(C, skip=(C.KUP == 0).values); ok, ne, p = verdict(r, base, bd); print(fmt('K2 skip when daily Kalman is down', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
# T1 exits
BAR = {}
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk not in set(C.tk): continue
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]
    H1 = H.resample('1h', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close'])
    for tf, B, step in (('15m', H, 15), ('1h', H1, 60)):
        s9, b9, s13, b13 = td(B.close.values, B.high.values, B.low.values); end = B.index + pd.Timedelta(minutes=step)
        BAR[(tk, tf)] = (end.values, B.close.values, s9, s13)
    BAR[(tk, '15m_close')] = H.close
T = {'T1a first sell 9': 2, 'T1b first sell 13': 3}; ALT = {k: C.copy() for k in T}; nalt = {k: 0 for k in T}
for i, r_ in enumerate(C.itertuples()):
    tf = '1h' if r_.h1 else '15m'; B = BAR.get((r_.tk, tf)); cl15 = BAR.get((r_.tk, '15m_close'))
    if B is None: continue
    e, x = np.datetime64(r_.entry), np.datetime64(r_.exit); end, cl = B[0], B[1]
    ep = cl15.get(pd.Timestamp(r_.entry) - pd.Timedelta(minutes=15)) if cl15 is not None else None
    if ep is None or not np.isfinite(ep): continue
    a, b = np.searchsorted(end, e, 'right'), np.searchsorted(end, x, 'left')                     # signal bars ending after the entry and before the vector exit
    for k, col in T.items():
        sig = np.where(B[col][a:b])[0]
        if len(sig): j = a + sig[0]; ALT[k].at[i, 'ret'] = cl[j] / ep - 1 - 2e-4; ALT[k].at[i, 'exit'] = pd.Timestamp(end[j]); nalt[k] += 1
for k in T:
    r, n = book(ALT[k]); ok, ne, p = verdict(r, base, bd)
    ch = ALT[k].ret != C.ret; print(fmt(k, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}  ({nalt[k]} of {len(C)} candidate trades exit early; those trades: vector exit {C.ret[ch].mean():+.2%} vs early {ALT[k].ret[ch].mean():+.2%})")
pd.to_pickle(dict(ALT=ALT, KUP=C.KUP), '/home/claude/data808/r821.pkl')
