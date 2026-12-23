"""823: per-flip volatility model + equal-risk sizing on the live large-cap book (IDEOLOGY 823)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
from vector_pine import run_state_machine
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
C['STOPD'] = np.nan; C['FVOL'] = np.nan; C['RVd'] = np.nan; C['RVw'] = np.nan; C['RVm'] = np.nan
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx): continue
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]
    H1 = H.resample('1h', origin='start_day', offset='9h30min', label='left', closed='left').agg(dict(open='first', high='max', low='min', close='last')).dropna(subset=['close'])
    lr = np.log(H.close).diff(); dRV = (lr ** 2).groupby(H.index.normalize()).sum(); dRV = dRV[dRV > 0]
    har = pd.DataFrame(dict(d=dRV, w=dRV.rolling(5).mean(), m=dRV.rolling(22).mean())).shift(1)       # known before the day opens
    ST = {}
    for tf, B, step in (('15m', H, 15), ('1h', H1, 60)):
        reg, lv, atr, _ = run_state_machine(B[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(B))))
        end = B.index + pd.Timedelta(minutes=step); end = end.where(end.time <= pd.Timestamp('16:00').time(), end.normalize() + pd.Timedelta(hours=16))
        ST[tf] = (pd.Series(np.arange(len(B)), index=end), np.asarray(lv, float), np.asarray(atr, float), B.close.values)
    lrv = lr.values; t15e = H.index + pd.Timedelta(minutes=15)
    for i in idx:
        e, x = pd.Timestamp(C.at[i, 'entry']), pd.Timestamp(C.at[i, 'exit']); s, lv, atr, cl = ST['1h' if C.at[i, 'h1'] else '15m']
        k = np.searchsorted(s.index.values, np.datetime64(e), 'right') - 1; j = int(s.values[k]) if k >= 0 else None      # last bar closed at or before the entry (09:30 entries = prior day's last bar)
        if j is not None and np.isfinite(lv[j]) and np.isfinite(atr[j]): C.at[i, 'STOPD'] = (cl[j] - (lv[j] - 0.35 * atr[j])) / cl[j]
        a, b = np.searchsorted(t15e, e, 'right'), np.searchsorted(t15e, x, 'right')
        if b - a >= 3: C.at[i, 'FVOL'] = np.nanstd(lrv[a:b])
        d = e.normalize()
        if d in har.index: C.loc[i, ['RVd', 'RVw', 'RVm']] = har.loc[d, ['d', 'w', 'm']].values
print(f"  stop distance <= 0 (close under the stop at the flip): {(C.STOPD <= 0).mean():.1%}"); C.loc[C.STOPD <= 0, 'STOPD'] = np.nan
print(f"flips {len(C):,}: with stop distance {C.STOPD.notna().mean():.0%}, realised flip vol {C.FVOL.notna().mean():.0%}, HAR {C.RVm.notna().mean():.0%}")
F = ['ATRP15', 'DATRP', 'RVd', 'RVw', 'RVm', 'SPYRV']   # STOPD dropped: rebuilt stop sits above the close on 45% of flips -> not the book's vector
Lx = np.log(C[F].clip(lower=1e-8)); C['LFV'] = np.log(C.FVOL); C['PRED'] = np.nan; C['month'] = C.entry.dt.to_period('M')
for m in sorted(C.month.unique()):
    ms = m.to_timestamp(); tr = (C.exit < ms) & (C.entry >= ms - pd.DateOffset(months=12)) & C.LFV.notna() & Lx.notna().all(axis=1)
    te = (C.month == m) & Lx.notna().all(axis=1)
    if tr.sum() < 500 or not te.any(): continue
    X = np.c_[np.ones(tr.sum()), Lx[tr].values]; beta = np.linalg.lstsq(X, C.LFV[tr].values, rcond=None)[0]
    C.loc[te, 'PRED'] = np.exp(np.c_[np.ones(te.sum()), Lx[te].values] @ beta)
y = C.entry.dt.year; ER = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
Z = C.dropna(subset=['PRED', 'FVOL'])
print('\nFORECAST QUALITY (Spearman with the realised flip vol | with |trade return|):')
for nm, col in (('rolling model', 'PRED'), ('ATRP15 alone', 'ATRP15'), ('stop distance alone', 'STOPD')):
    zz = Z.dropna(subset=[col]); print(f"  {nm:20s} all {spearmanr(zz[col], zz.FVOL)[0]:+.2f} | {spearmanr(zz[col], zz.ret.abs())[0]:+.2f} || " + ' '.join(f"{e} {spearmanr(zz[col][zz.entry.dt.year.between(a, b)], zz.FVOL[zz.entry.dt.year.between(a, b)])[0]:+.2f}" for e, a, b in ER))
Q = C.dropna(subset=['PRED']).copy(); Q['q'] = Q.groupby(Q.entry.dt.year).PRED.transform(lambda s: pd.qcut(s, 5, labels=False) + 1)
print('\nBY FORECAST-VOL FIFTH (within year): mean ret | mean ret / forecast vol | win%')
print('  ' + ' | '.join(f"Q{k} {g.ret.mean():+.2%} | {(g.ret / g.PRED).mean():+.2f} | {(g.ret > 0).mean():.0%}" for k, g in Q.groupby('q')))
# ---- book with weights
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(W=None):
    Y = C.assign(w=(1 / 6) if W is None else W).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0
    for e, x, r, tk, w in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values, Y.w.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t_, h in hist if t_ < t0]; win = [h for t_, h in hist if t_ >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k, _ in op): continue
        w = min(w, 1 - sum(q[2] for q in op))
        if w <= 1e-6: continue
        op.append((x, tk, w)); pend.append((x, r * w)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r * w
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n): c = mstats(r); return f"  {nm:32s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
def wts(col):
    s = C[col]; med = pd.Series(s.values, index=C.entry).sort_index().rolling('365D', min_periods=200).median().shift(1)
    m = pd.Series(med.values, index=pd.Series(C.entry).sort_values().index).reindex(C.index)
    return ((1 / 6) * np.clip(m / s, 0.5, 2.0)).fillna(1 / 6)
base, nb = book(); print('\nBOOKS'); print(fmt('BASE (equal weight)', base, nb))
for nm, col in (('S1 equal risk (flip-vol model)', 'PRED'), ('S2 equal risk to the vector stop', 'STOPD')):
    W = wts(col); r, n = book(W); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'} (weights x{(W * 6).quantile(.1):.2f}-x{(W * 6).quantile(.9):.2f})")
C[['tk', 'entry', 'STOPD', 'FVOL', 'PRED']].to_pickle('/home/claude/data808/r823.pkl')
