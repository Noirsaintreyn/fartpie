"""885 (c): month-end flow gate on the live long-only book (IDEOLOGY 885 c)."""
import glob, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_875_fullopt.py').read(); _p = src[:src.index("C['R0'] = C.RATIO;")]; _p = _p.replace(_p[_p.index('print("(1) per trade'):_p.index('def tpct')], ''); exec(_p)
from clean877 import flag_candidates, bars15c
files = sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'))
C = C.reset_index(drop=True); C = C[~flag_candidates(C, files)].reset_index(drop=True)
E = pd.read_pickle('/home/claude/data883/events883c.pkl'); E = E[E.ld < '2026-12-01']; Em = E.set_index('ld')
C['d0'] = C.entry.dt.normalize(); C['isld'] = C.d0.isin(Em.index); fx = C.d0.map(Em.fix); C['pm'] = C.isld & (C.entry > fx)
sig = np.where(C.pm, C.d0.map(Em.rel_ACWX), C.d0.map(Em.spym)); C['al'] = C.isld & (sig < 0) & ~C.h1.astype(bool); C['ag'] = C.isld & (sig > 0) & ~C.h1.astype(bool); C['w'] = 1.0; C['R0'] = C.RATIO
hd = (C.exit - C.entry).dt.total_seconds() / 86400; print(f"median hold (calendar days): 15m candidates {hd[~C.h1.astype(bool)].median():.2f}, 1h candidates {hd[C.h1.astype(bool)].median():.2f}; share closed same day: 15m {(C.exit.dt.normalize() == C.entry.dt.normalize())[~C.h1.astype(bool)].mean():.0%}, 1h {(C.exit.dt.normalize() == C.entry.dt.normalize())[C.h1.astype(bool)].mean():.0%}")
print(f"GATE ON 15m CANDIDATES ONLY. book candidates {len(C):,}; on month-ends {C.isld.sum()} (aligned {C.al.sum()}, against {C.ag.sum()}); candidate avg ret aligned {C[C.al].ret.mean():+.2%} against {C[C.ag].ret.mean():+.2%} other {C[~C.isld].ret.mean():+.2%}")
exec(src.split('\n')[48])
bars = {}
def mtm_w(rows):
    pnl = pd.Series(0.0, index=bd)
    for r in rows.itertuples():
        if r.tk not in bars: bars[r.tk] = bars15c([f for f in files if f.split('/')[-1].split('_15m')[0] == r.tk][0])
        H = bars[r.tk]; e = pd.Timestamp(r.entry); x = pd.Timestamp(r.exit)
        k0 = H.index.searchsorted(e - pd.Timedelta('15min'))
        if k0 >= len(H): continue
        p0 = H.close.iat[k0] if H.index[k0] == e - pd.Timedelta('15min') else H.open.iat[k0] if H.index[k0] == e else np.nan
        if not p0 == p0: continue
        kx = H.index.searchsorted(x); xpx = H.open.iat[min(kx, len(H) - 1)]; xd = H.index[min(kx, len(H) - 1)].normalize(); seg = H.iloc[k0:kx]
        dc = seg.groupby(seg.index.normalize()).close.last(); path = (dc / p0)[lambda s: s.index < xd]; path[xd] = xpx / p0 - .0002
        inc = path.diff(); inc.iloc[0] = path.iloc[0] - 1; inc = inc[inc.index.isin(bd)]; pnl.loc[inc.index] += r.w * inc.values / 6
    nav = (1 + pnl).cumprod(); return (nav / nav.cummax() - 1).min()
base, tk0, _ = book(C, 'R0'); c0 = mstats(base); dd0 = mtm_w(C.loc[tk0])
print(fmt('live book (ratio order)', base, len(tk0)) + f" | DD marked daily {dd0:6.1%} | " + ' '.join(f"{e} {ec(base, a, b):+.2%}" for e, (a, b) in E3))
for nm, a_, g_ in (('against half size', 1.0, .5), ('against skipped', 1.0, 0), ('aligned x1.5, against half', 1.5, .5), ('aligned x1.5, against skipped', 1.5, 0)):
    Y = C.copy()
    if g_ == 0: Y = Y[~Y.ag].reset_index(drop=True)
    Y['w'] = np.where(Y.al, a_, np.where(Y.ag, g_, 1.0)); Y['ret'] = Y.ret * Y.w
    r, tk_, _ = book(Y, 'R0'); c = mstats(r); ok, ne, pv = verdict(r, base, bd); dd = mtm_w(Y.loc[tk_])
    eras = {e: (ec(r, a, b), ec(base, a, b)) for e, (a, b) in E3}; worse = [e for e, (x, y) in eras.items() if x < y - .001]
    better = c[0] > c0[0] and c[1] >= c0[1] and dd >= dd0 and all(e == '22-23' for e in worse)
    print(fmt(nm, r, len(tk_)) + f" | DD marked daily {dd:6.1%} | " + ' '.join(f"{e} {x:+.2%}" for e, (x, y) in eras.items()) + f" | 740 {ne}/3 P {pv:.0%} | WHOLE-BOOK: {'BETTER' if better else 'no'}")
