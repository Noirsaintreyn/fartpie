"""824: per-flip vol forecast to pick the biggest moving flips (IDEOLOGY 824)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True); R = pd.read_pickle('/home/claude/data808/r823.pkl'); C['PRED'] = R.PRED.values; C['MFE'] = np.nan
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx): continue
    H = bars15(f); H = H[(H.index.time >= pd.Timestamp('09:30').time()) & (H.index.time < pd.Timestamp('16:00').time())]; end = (H.index + pd.Timedelta(minutes=15)).values
    hi, cl = H.high.values, H.close.values
    for i in idx:
        e, x = np.datetime64(C.at[i, 'entry']), np.datetime64(C.at[i, 'exit']); k = np.searchsorted(end, e, 'right') - 1; b = np.searchsorted(end, x, 'right')
        if k >= 0 and b > k + 1: C.at[i, 'MFE'] = hi[k + 1:b].max() / cl[k] - 1
y = C.entry.dt.year; ER = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
Z = C.dropna(subset=['PRED', 'MFE']).copy(); Z['q'] = Z.groupby(Z.entry.dt.year).PRED.transform(lambda s: pd.qcut(s, 5, labels=False) + 1)
Z['big'] = Z.groupby(Z.entry.dt.year).MFE.transform(lambda s: s >= s.quantile(.9))
print(f"flips with forecast and run: {len(Z):,}")
print(f"  Spearman forecast vs run (MFE) {spearmanr(Z.PRED, Z.MFE)[0]:+.2f} (" + ' '.join(f"{e} {spearmanr(Z.PRED[Z.entry.dt.year.between(a, b)], Z.MFE[Z.entry.dt.year.between(a, b)])[0]:+.2f}" for e, a, b in ER)
      + f"); vs |ret| {spearmanr(Z.PRED, Z.ret.abs())[0]:+.2f}; ratio vs run {spearmanr(Z.RATIO, Z.MFE)[0]:+.2f}")
print('  by forecast fifth: ' + ' | '.join(f"Q{k} run {g.MFE.median():.2%} med, share of biggest movers {g.big.mean() / Z.big.mean() * .1:.0%}, ret {g.ret.mean():+.2%}" for k, g in Z.groupby('q')))
print(f"  biggest movers (top 10% run each year) found in the top forecast fifth: {Z[Z.big].q.eq(5).mean():.0%} (random 20%); in the top two fifths {Z[Z.big].q.ge(4).mean():.0%}")
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def trail_pct(col):
    s = pd.Series(C[col].values, index=C.entry); o = np.argsort(C.entry.values, kind='stable'); out = np.full(len(C), np.nan); v = C[col].values; t = C.entry.values
    for j in range(len(o)):
        i = o[j]; lo = np.searchsorted(t[o], t[i] - np.timedelta64(365, 'D')); hist = v[o[lo:j]]; hist = hist[np.isfinite(hist)]
        if len(hist) >= 200 and np.isfinite(v[i]): out[i] = (hist < v[i]).mean()
    return pd.Series(out, index=C.index)
C['P_PRED'] = trail_pct('PRED'); C['P_RATIO'] = trail_pct('RATIO')
def book(key=None, skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.assign(k=-Y.RATIO if key is None else -key[Y.index].fillna(-1)).sort_values(['entry', 'k', 'h1', 'tk'], kind='stable')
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
def fmt(nm, r, n): c = mstats(r); return f"  {nm:34s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print('\nBOOKS'); print(fmt('BASE (ratio order)', base, nb))
for nm, kw in (('B1 biggest forecast move first', dict(key=C.PRED)), ('B2 ratio pct + forecast pct', dict(key=C.P_RATIO.fillna(.5) + C.P_PRED.fillna(.5))),
               ('B3 ratio order, skip bottom fifth', dict(skip=(C.P_PRED < .2).values))):
    r, n = book(**kw); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
