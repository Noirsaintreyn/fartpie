"""877b/c: exits from daily options signals (ratio / flow / vega-vanna). Exit at the 09:45 close of the session after the first completed day of the hold that flags."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from clean877 import bars15c as bars15, flag_candidates
C = pd.read_pickle('/home/claude/data833/c851.pkl').reset_index(drop=True)
pct = lambda s: s.rolling(252, min_periods=120).rank(pct=True)
R = pd.read_pickle('/home/claude/data867/ratio877.pkl'); D = pd.read_pickle('/home/claude/data867/greekflow877.pkl'); K = pd.read_pickle('/home/claude/data867/skew872.pkl')
S = {}
for tk in set(C.tk):
    f = pd.DataFrame()
    r = R[R.tk == tk].set_index('date')
    if len(r): f = f.join(pd.DataFrame({'r': r.r, 'med20': r.med20}), how='outer')
    g = D[D.tk == tk].set_index('day')
    if len(g):
        f = f.join(pd.DataFrame({'VCSp': pct(g.VCS), 'VNAFp': pct(g.VNAF), 'VNAOId5p': pct(g.VNAOI.diff(5)), 'VEGp': pct(g.vv), 'PCVcp': pct(np.log(g.PCV.clip(lower=.01)))}), how='outer')
    k = K[K.tk == tk].set_index('day')
    if len(k): f = f.join(pd.DataFrame({'RRd5p': pct(k.RR25.diff(5))}), how='outer')
    try:
        o = pd.read_csv(f'/home/claude/wt_main/live_data/opt_feat_seed/{tk}.csv', parse_dates=['date']).sort_values('date').set_index('date')
        f = f.join(pd.DataFrame({'PCVp': pct(np.log(o.pc_vol.clip(lower=.01))), 'SKWd5p': pct(o['skew'].diff(5))}), how='outer')
    except FileNotFoundError: pass
    S[tk] = f.sort_index()
def flags(f, ratio):
    g = lambda c: f[c] if c in f else pd.Series(np.nan, index=f.index)
    return {'RAT1': g('r') < 1.0, 'RAT2': g('r') < .5 * ratio, 'RAT3': g('med20') < 1.5,
            'PCVH': g('PCVp') >= .8, 'PCVL': g('PCVp') <= .2, 'SKW': g('SKWd5p') >= .8, 'RR': g('RRd5p') <= .2,
            'VCS': g('VCSp') <= .2, 'VNAF': g('VNAFp') <= .2, 'VNAOI': g('VNAOId5p') <= .2,
            'PAIR1': (g('PCVcp') >= .8) & (g('VNAFp') <= .2), 'PAIR2': (g('PCVcp') >= .8) & (g('VEGp') >= .8), 'PAIR3': (g('VCSp') <= .2) & (g('VNAFp') <= .2)}
RULES = list(flags(pd.DataFrame(index=[pd.Timestamp('2020-01-01')]), 2).keys())
out = {r: (np.full(len(C), np.nan), np.full(len(C), np.nan, dtype='datetime64[ns]')) for r in RULES}; cover = {r: np.zeros(len(C), bool) for r in RULES}
for fpath in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = fpath.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx) or not len(S[tk]): continue
    H = bars15(fpath); ends = (H.index + pd.Timedelta('15min')).values; days = H.index.normalize(); cl = H.close.values; op = H.open.values
    firstbar = np.r_[True, days[1:] != days[:-1]]; fb_idx = np.where(firstbar)[0]; fb_day = days[firstbar].values      # first bar of each session -> its close = the 09:45 exit
    f = S[tk]
    for i in idx:
        e, x0 = np.datetime64(C.at[i, 'entry']), np.datetime64(C.at[i, 'exit']); k0 = np.searchsorted(ends, e, 'left')
        if k0 >= len(cl): continue
        p0 = cl[k0] if ends[k0] == e else op[min(np.searchsorted(H.index.values, e, 'left'), len(op) - 1)]
        ed = pd.Timestamp(e).normalize(); hold = f[(f.index >= ed) & (f.index < pd.Timestamp(x0).normalize())]
        if not len(hold): continue
        F = flags(hold, C.at[i, 'RATIO'])
        for rn, fl in F.items():
            cover[rn][i] = fl.notna().any() if fl.dtype != bool else hold.notna().any(axis=1).any()
            hit = fl[fl.fillna(False).astype(bool)]
            if not len(hit): continue
            j = np.searchsorted(fb_day, np.datetime64(hit.index[0]), 'right')                                              # next session's first bar
            if j >= len(fb_idx): continue
            k = fb_idx[j]
            if ends[k] >= x0 or ends[k] <= e: continue
            out[rn][0][i] = cl[k] / p0 - 1 - .0002; out[rn][1][i] = ends[k]
for rn, (rr, tt) in out.items(): C[f'ret_{rn}'] = np.where(np.isfinite(rr), rr, C.ret); C[f'exit_{rn}'] = np.where(np.isnat(tt), C.exit.values, tt); C[f'hit_{rn}'] = np.isfinite(rr)
C['glitch'] = flag_candidates(C, sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'))); print('candidates touching a bad print:', int(C.glitch.sum()), C.loc[C.glitch, 'tk'].value_counts().to_dict())
C.to_pickle('/home/claude/data833/c877d.pkl')
print('cut early:', {r: f"{C[f'hit_{r}'].mean():.0%}" for r in RULES})
print('avg candidate:', {r: round(C[f'ret_{r}'].mean() * 100, 3) for r in RULES}, 'base', round(C.ret.mean() * 100, 3))
