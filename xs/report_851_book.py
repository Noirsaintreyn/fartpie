"""851: the large-cap book with the ENTRY confirmation and expected-move selection (IDEOLOGY 851)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True); R8 = pickle.load(open('/home/claude/data808/r828.pkl', 'rb')); C['RUNF'] = R8['M0 12m monthly'].values
C['c2_entry'] = pd.NaT; C['c2_ret'] = np.nan
def atr(h, l, c):
    pc = np.r_[np.nan, c[:-1]]; return pd.Series(np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1)).ewm(alpha=1 / 14, adjust=False).mean().values
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx): continue
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]
    G1 = H.groupby([H.index.normalize(), pd.Grouper(freq='1h', origin='start_day', offset='9h30min')]).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last')).dropna()
    G1.index = G1.index.get_level_values(1)
    for nm, Q, L_ in (('15m', H, pd.Timedelta('15min')), ('1h', G1, pd.Timedelta('1h'))):
        st = Q.index; end = np.minimum((st + L_).values, (st.normalize() + pd.Timedelta('16h')).values); a = atr(Q.high.values, Q.low.values, Q.close.values); cl = Q.close.values
        H_open_t = H.index.values; H_open = H.open.values
        for i in idx:
            if (C.at[i, 'h1'] and nm != '1h') or (not C.at[i, 'h1'] and nm != '15m'): continue
            e, x = np.datetime64(C.at[i, 'entry']), np.datetime64(C.at[i, 'exit']); k = np.searchsorted(end, e, 'right') - 1
            if k < 14: continue
            xb = np.searchsorted(H_open_t, x)
            if xb >= len(H_open): continue
            xpx = H_open[xb]; lvl = cl[k] + .5 * a[k]
            for m in range(k + 1, len(cl)):
                if end[m] > x: break
                if cl[m] >= lvl: C.at[i, 'c2_entry'] = pd.Timestamp(end[m]); C.at[i, 'c2_ret'] = xpx / cl[m] - 1 - .0002; break
C.to_pickle('/home/claude/data833/c851.pkl')
print(f"candidates {len(C):,}; confirmed {C.c2_ret.notna().mean():.0%}; mean ret flip entry {C.ret.mean():+.3%} vs confirmed {C.c2_ret.mean():+.3%} (on confirmed only flip {C.ret[C.c2_ret.notna()].mean():+.3%})")
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def trail_pct(col):
    o = np.argsort(C.entry.values, kind='stable'); out = np.full(len(C), np.nan); v = C[col].values; t = C.entry.values
    for j in range(len(o)):
        i = o[j]; lo = np.searchsorted(t[o], t[i] - np.timedelta64(365, 'D')); hist = v[o[lo:j]]; hist = hist[np.isfinite(hist)]
        if len(hist) >= 200 and np.isfinite(v[i]): out[i] = (hist < v[i]).mean()
    return out
C['P_RUN'] = trail_pct('RUNF')
def book(Y, prio1h=False):
    Y = Y.assign(k=-Y.RATIO, pr=(~Y.h1).astype(int) if prio1h else 0).sort_values(['entry', 'pr', 'k', 'h1', 'tk'], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0
    for e, x, r, tk in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / 6); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t_, h in hist if t_ < t0]; win = [h for t_, h in hist if t_ >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k in op): continue
        op.append((x, tk)); pend.append((x, r)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / 6
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n): c = mstats(r); return f"  {nm:44s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
CONF = C[C.c2_ret.notna()].assign(entry=lambda z: z.c2_entry, ret=lambda z: z.c2_ret)
skip15 = (~C.h1) & (C.P_RUN < .4)
base, nb = book(C); print('\nBOOKS'); print(fmt('BASE (flip entry, ratio order)', base, nb))
for nm, Y, kw in (('B1 ENTRY confirmation', CONF, {}), ('B2 skip bottom-2/5 expected-move 15m', C[~skip15], {}),
                  ('B3 confirmation + skip bottom-2/5 15m', CONF[~skip15.loc[CONF.index]], {}), ('B4 confirmation + 1h first', CONF, dict(prio1h=True))):
    r, n = book(Y, **kw); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
    print('      by year vs base: ' + ' '.join(f"{y} {r[r.index.year == y].sum():+.1%}/{base[base.index.year == y].sum():+.1%}" for y in range(2019, 2027)))
