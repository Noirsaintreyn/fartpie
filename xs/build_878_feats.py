"""878: option inputs at every lc flip (both sides) + vol-structure / IV inputs at the lc BEAR flips (IDEOLOGY 878)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
pct = lambda s: s.rolling(252, min_periods=120).rank(pct=True)
R = pd.read_pickle('/home/claude/data867/ratio877.pkl'); D = pd.read_pickle('/home/claude/data867/greekflow877.pkl'); K = pd.read_pickle('/home/claude/data867/skew872.pkl')
rows = []
for tk in sorted(set(D.tk) | set(R.tk) | {f.split('/')[-1][:-4] for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv')}):
    f = pd.DataFrame()
    r = R[R.tk == tk].set_index('date')
    if len(r): f = f.join(pd.DataFrame({'RAT': pct(r.r)}), how='outer')
    g = D[D.tk == tk].set_index('day')
    if len(g): f = f.join(pd.DataFrame({'VCS': pct(g.VCS), 'VNAF': pct(g.VNAF), 'dVNAOI5': pct(g.VNAOI.diff(5)), 'VEG': pct(g.vv)}), how='outer')
    k = K[K.tk == tk].set_index('day')
    if len(k): f = f.join(pd.DataFrame({'RR5': pct(k.RR25.diff(5))}), how='outer')
    try:
        o = pd.read_csv(f'/home/claude/wt_main/live_data/opt_feat_seed/{tk}.csv', parse_dates=['date']).sort_values('date').set_index('date')
        f = f.join(pd.DataFrame({'PCV': pct(np.log(o.pc_vol.clip(lower=.01))), 'SKW5': pct(o['skew'].diff(5))}), how='outer')
    except FileNotFoundError: pass
    if len(f): f.index.name = 'od'; rows.append(f.reset_index().assign(tk=tk))
O = pd.concat(rows); O['od'] = pd.to_datetime(O.od).astype('datetime64[ns]'); O = O.sort_values('od'); O.to_pickle('/home/claude/data867/opt878.pkl')
print('option table:', O.tk.nunique(), 'names', O.od.min().date(), O.od.max().date()); print(O.drop(columns=['tk', 'od']).notna().groupby(O.tk).any().sum().to_dict())
# vol structure + IV at the lc BEAR flips: reuse 870's builders
src = open('xs/build_870_volstruct.py').read(); exec(src[:src.index("for f in sorted(glob.glob(")])
A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; KEEP = A[(A.book == 'lc') & (A.side == -1)][['book', 'tf', 'tk', 't']].copy(); KEEP['t'] = pd.to_datetime(KEEP.t)
for f in sorted(glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk not in D6 or tk not in set(KEEP.tk): continue
    x = pd.read_parquet(f); x['datetime'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = x.drop_duplicates('datetime').set_index('datetime').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b = b[b.volume > 0]
    rth = b[(b.index.time >= pd.Timestamp('09:30').time()) & (b.index.time < pd.Timestamp('16:00').time())]
    F = feats(rth, 15, 8, 8, 80, 26, 4); Dd = daily_feats(dn(D6[tk]), tk); attach('lc', '15m', tk, F, Dd); attach('lc', '1h', tk, F, Dd)
V = pd.concat(ROWS, ignore_index=True); V.to_pickle('/home/claude/data833/r878_volbear.pkl'); print(V.groupby('tf').size().to_dict(), V[['HAWK', 'JSH', 'IV']].notna().mean().round(2).to_dict())
