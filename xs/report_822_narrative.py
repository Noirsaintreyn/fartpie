"""822: analyst actions + non-earnings 8-K news at the flip, live large-cap book (IDEOLOGY 822)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True); C['day'] = C.entry.dt.normalize()
A = pd.read_pickle('/home/claude/data822/analyst.pkl'); K = pd.read_pickle('/home/claude/data822/k8.pkl')
A['ratio'] = np.where((A.priorPriceTarget > 0) & (A.currentPriceTarget > 0), A.currentPriceTarget / A.priorPriceTarget - 1, np.nan)
A['up'] = (A.Action == 'up') | (A.ratio >= .10); A['dn'] = (A.Action == 'down') | (A.ratio <= -.10)
A['d'] = A.GradeDate.dt.normalize(); A['pre'] = A.GradeDate.dt.hour * 60 + A.GradeDate.dt.minute < 570          # same-day only if stamped before 09:30 (premarket under UTC or ET)
KEEP = {'1.01', '1.02', '2.01', '2.03', '2.05', '2.06', '3.02', '5.02', '7.01', '8.01'}
its = K['items'].astype(str).str.replace(';', ',').str.split(',')
K = K[its.apply(lambda s: '2.02' not in s and bool(KEEP & set(x.strip() for x in s)))].copy()
K['acc'] = pd.to_datetime(K.accept, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); print(f"analyst actions: up {A.up.sum():,}, down {A.dn.sum():,}; non-earnings 8-Ks {len(K):,}")
def flag(ev, tcol, mask=None):
    out = np.zeros(len(C), bool); E = ev if mask is None else ev[mask]; g = {t: x for t, x in E.groupby('tk')}
    for i, (tk, e, d) in enumerate(zip(C.tk, C.entry, C.day)):
        x = g.get(tk)
        if x is None: continue
        lo = d - pd.offsets.BDay(5)
        if tcol == 'A': m = ((x.d >= lo) & (x.d < d)) | ((x.d == d) & x.pre)
        else: m = (x.acc >= lo) & (x.acc < e)
        out[i] = m.any()
    return out
C['A_UP'] = flag(A, 'A', A.up); C['A_DN'] = flag(A, 'A', A.dn); C['NEWS'] = flag(K, 'K')
y = C.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
print('\nPER FLIP (mean ret, ON vs OFF):')
for f in ('A_UP', 'A_DN', 'NEWS'):
    on = C[f]; t = (C.ret[on].mean() - C.ret[~on].mean()) / np.sqrt(C.ret[on].var() / on.sum() + C.ret[~on].var() / (~on).sum())
    print(f"  {f:5s} on {on.mean():.1%} of flips | all {C.ret[on].mean():+.2%} vs {C.ret[~on].mean():+.2%} (t {t:+.1f}) | " + ' | '.join(f"{e} {C.ret[on & y.between(a, b)].mean():+.2%} vs {C.ret[~on & y.between(a, b)].mean():+.2%}" for e, a, b in ERAS))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(skip=None, prio=None):
    Y = C if skip is None else C[~skip]
    Y = Y.assign(pr=0.0 if prio is None else -prio[Y.index].astype(float)).sort_values(['entry', 'pr', 'RATIO', 'h1', 'tk'], ascending=[True, True, False, True, True], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0; took = []
    for idx, e, x, r, tk in zip(Y.index, Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / 6); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t_, h in hist if t_ < t0]; win = [h for t_, h in hist if t_ >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k in op): continue
        op.append((x, tk)); pend.append((x, r)); n += 1; took.append(idx); d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / 6
    return pd.Series(pnl).reindex(bd).fillna(0.0), n, took
def fmt(nm, r, n): c = mstats(r); return f"  {nm:26s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb, took = book(); T = C.loc[took]; print('\nBOOKS'); print(fmt('BASE (live rules)', base, nb))
print('  taken trades with the flag: ' + ', '.join(f"{f} {T[f].mean():.1%} ({T.ret[T[f]].mean():+.2%} vs {T.ret[~T[f]].mean():+.2%})" for f in ('A_UP', 'A_DN', 'NEWS')))
for nm, kw in (('PRIORITY analyst-up first', dict(prio=C.A_UP)), ('SKIP analyst-down', dict(skip=C.A_DN.values)), ('PRIORITY non-earnings news', dict(prio=C.NEWS))):
    r, n, _ = book(**kw); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
C[['tk', 'entry', 'A_UP', 'A_DN', 'NEWS']].to_pickle('/home/claude/data822/flags.pkl')
