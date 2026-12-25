"""877: disagreement exits for every large-cap book candidate (IDEOLOGY 877)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '/home/claude/wt_main')
from clean877 import bars15c as bars15, flag_candidates
from vector_pine import run_state_machine
C = pd.read_pickle('/home/claude/data833/c851.pkl').reset_index(drop=True)
spy = bars15(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/SPY_15m_*.parquet')[0]); spy_c = spy.close
O = {}
for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv'):
    x = pd.read_csv(f, parse_dates=['date']).sort_values('date').set_index('date')
    x['PCVP'] = np.log(x.pc_vol.clip(lower=.01)).rolling(252, min_periods=120).apply(lambda w: (w[:-1] < w[-1]).mean() if np.isfinite(w[-1]) else np.nan, raw=True)
    d5 = x['skew'].diff(5); x['SKWUP'] = d5 >= d5.rolling(252, min_periods=120).quantile(.8); O[f.split('/')[-1][:-4]] = x
RULES = ['VWAP', 'RS', 'BURST', 'LTF', 'OPT', 'ANY2']; out = {r: (np.full(len(C), np.nan), np.full(len(C), np.nan, dtype='datetime64[ns]')) for r in RULES}
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk == tk)[0]
    if not len(idx): continue
    H = bars15(f); day = H.index.normalize(); end = H.index + pd.Timedelta('15min')
    tp = (H.high + H.low + H.close) / 3; pv = (tp * H.volume).groupby(day).cumsum(); vv = H.volume.groupby(day).cumsum(); vwap = (pv / vv).values
    first = np.r_[True, day[1:] != day[:-1]]; r = np.log(H.close.values / np.where(first, H.open.values, np.r_[np.nan, H.close.values[:-1]]))
    slot = ((H.index - day - pd.Timedelta('9h30min')) / pd.Timedelta('15min')).astype(int)
    P = pd.DataFrame({'day': day, 'slot': slot, 'a': np.abs(r)}); prof = P.pivot_table(index='day', columns='slot', values='a', aggfunc='mean').rolling(20, min_periods=10).mean().shift(1)
    sg = P.merge(prof.stack().rename('s').reset_index().rename(columns={'level_1': 'slot'}), on=['day', 'slot'], how='left').s.values * 1.25; z = r / sg
    reg15 = np.asarray(run_state_machine(H[['open', 'high', 'low', 'close']].reset_index(drop=True).assign(datetime=np.arange(len(H))))[0])
    sc = spy_c.reindex(H.index).ffill().values; cl = H.close.values; ends = end.values; ox = O.get(tk)
    for i in idx:
        e, x0 = np.datetime64(C.at[i, 'entry']), np.datetime64(C.at[i, 'exit']); k0 = np.searchsorted(ends, e, 'left')            # bar that closes at the entry
        if k0 >= len(cl) or ends[k0] != e:
            k0 = np.searchsorted(H.index.values, e, 'left')                                                                   # 09:30 entries (open fill)
            if k0 >= len(cl): continue
            p0 = H.open.values[k0]; start = k0
        else: p0 = cl[k0]; start = k0 + 1
        kx = np.searchsorted(H.index.values, x0, 'left')                                                                      # the original exit bar (open fill)
        if kx <= start: continue
        atrp = C.at[i, 'DATRP'] if np.isfinite(C.at[i, 'DATRP']) else .02; s0 = sc[k0] if np.isfinite(sc[k0]) else np.nan
        seg = np.arange(start, kx)
        d_vwap = cl[seg] < vwap[seg]; d_rs = ((cl[seg] / p0 - 1) - (sc[seg] / s0 - 1)) < -.5 * atrp; d_burst = z[seg] < -2.5
        d_ltf = (reg15[seg] != 1) if C.at[i, 'h1'] else np.zeros(len(seg), bool)
        cnt = d_vwap.astype(int) + d_rs.astype(int) + d_burst.astype(int) + d_ltf.astype(int)
        flags = {'VWAP': d_vwap, 'RS': d_rs, 'BURST': d_burst, 'LTF': d_ltf, 'ANY2': cnt >= 2}
        if ox is not None:
            ed = pd.Timestamp(e).normalize(); row = ox[ox.index >= ed].head(1)
            bad = bool(len(row) and ((row.PCVP.iat[0] < 1 / 3) or bool(row.SKWUP.iat[0])))
            nxt = np.where(pd.DatetimeIndex(ends[seg]).normalize() > ed)[0]
            o = np.zeros(len(seg), bool)
            if bad and len(nxt): o[nxt[0]] = True
            flags['OPT'] = o
        for rname, fl in flags.items():
            hit = np.where(fl)[0]
            if len(hit): k = seg[hit[0]]; out[rname][0][i] = cl[k] / p0 - 1 - .0002; out[rname][1][i] = ends[k]
for rname, (rr, tt) in out.items(): C[f'ret_{rname}'] = np.where(np.isfinite(rr), rr, C.ret); C[f'exit_{rname}'] = np.where(np.isnat(tt), C.exit.values, tt); C[f'hit_{rname}'] = np.isfinite(rr)
C['glitch'] = flag_candidates(C, sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'))); print('candidates touching a bad print:', int(C.glitch.sum()), C.loc[C.glitch, 'tk'].value_counts().to_dict())
C.to_pickle('/home/claude/data833/c877.pkl'); print(C[[f'hit_{r}' for r in RULES]].mean().round(2).to_dict()); print({r: round(C[f'ret_{r}'].mean() * 100, 3) for r in RULES}, 'base', round(C.ret.mean() * 100, 3))
