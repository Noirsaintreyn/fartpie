"""877: the book with disagreement exits (IDEOLOGY 877)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from clean877 import bars15c as bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data833/c877.pkl'); C = C[~C.glitch].reset_index(drop=True); print('dropped candidates touching a bad print (base included)'); RULES = ['VWAP', 'RS', 'BURST', 'LTF', 'OPT', 'ANY2']
print('share of candidates cut early:', {r: f"{C[f'hit_{r}'].mean():.0%}" for r in RULES})
src = open('xs/report_873_rank.py').read(); exec(src[src.index('bd = pd.bdate_range'):src.index('bars = {}')]); exec(src[src.index('def fmt('):].split('\n')[0])
bars = {}
for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk in set(C.tk): bars[tk] = bars15(f)
def mtm2(rows, rcol, xcol, hcol):
    pnl = pd.Series(0.0, index=bd)
    for r in rows.itertuples():
        H = bars[r.tk]; e = pd.Timestamp(r.entry); x = pd.Timestamp(getattr(r, xcol)); early = bool(getattr(r, hcol)) if hcol else False
        k0 = H.index.searchsorted(e - pd.Timedelta('15min'))
        if k0 >= len(H): continue
        p0 = H.close.iat[k0] if H.index[k0] == e - pd.Timedelta('15min') else H.open.iat[k0] if H.index[k0] == e else np.nan
        if not p0 == p0: continue
        if early: kx = H.index.searchsorted(x - pd.Timedelta('15min')); xpx = H.close.iat[min(kx, len(H) - 1)]; xd = x.normalize(); seg = H.iloc[k0:kx + 1]
        else: kx = H.index.searchsorted(x); xpx = H.open.iat[min(kx, len(H) - 1)]; xd = H.index[min(kx, len(H) - 1)].normalize(); seg = H.iloc[k0:kx]
        dc = seg.groupby(seg.index.normalize()).close.last(); path = (dc / p0)[lambda s: s.index < xd]; path[xd] = xpx / p0 - .0002
        inc = path.diff(); inc.iloc[0] = path.iloc[0] - 1; inc = inc[inc.index.isin(bd)]; pnl.loc[inc.index] += inc.values / 6
    nav = (1 + pnl).cumprod(); return (nav / nav.cummax() - 1).min()
C['R0'] = C.RATIO; base, tk0, _ = book(C, 'R0'); T0 = C.loc[tk0]; dd0 = mtm2(T0, 'ret', 'exit', None)
print(fmt('vector exit only (live)', base, len(tk0)) + f" | DD marked daily {dd0:6.1%} | avg trade {T0.ret.mean():+.3%} | " + ' '.join(f"{e} {ec(base, a, b):+.1%}" for e, (a, b) in E3))
for rn in RULES:
    Y = C.assign(ret=C[f'ret_{rn}'], exit=pd.to_datetime(C[f'exit_{rn}'])); r, tk_, _ = book(Y, 'R0'); ok, ne, pv = verdict(r, base, bd); T = Y.loc[tk_]
    dd = mtm2(T, 'ret', 'exit', f'hit_{rn}')
    print(fmt(f'+ exit when {rn}', r, len(tk_)) + f" | DD marked daily {dd:6.1%} | avg trade {T.ret.mean():+.3%} (cut early {T[f'hit_{rn}'].mean():.0%}) | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3) + f" | eras {ne}/3 P {pv:.0%} -> {'PASS' if ok else 'fail'}")
