"""909 diagnostic (not a tradable exit): where the option value sits. For TOP flips: time to the run peak and the option value at the peak (entry IV, upper bound) vs at the vector exit."""
import glob, numpy as np, pandas as pd, warnings
from scipy.special import ndtr
warnings.filterwarnings('ignore'); R = 0.04; LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'
def bs(S, K, T, s):
    T = np.maximum(T, 1e-6); d1 = (np.log(S / K) + (R + .5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T); return S * ndtr(d1) - K * np.exp(-R * T) * ndtr(d2)
O = pd.concat([pd.read_pickle('/home/claude/data909/opt909.pkl'), pd.read_pickle('/home/claude/data909/opt909_D.pkl')]); O = O[O.TOP & O['var'].isin(['D-ATM', 'W-ATM'])].copy()
out = []
for tk, g in O.groupby('tk'):
    f = sorted(glob.glob(f'{LSE}{tk}_15m_*.parquet'))[-1]; b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index(); m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]
    for r in g.itertuples():
        w = b[(b.index >= r.te) & (b.index < r.tx)]
        if not len(w): continue
        i = w.high.values.argmax(); tp = w.index[i] + pd.Timedelta('15min'); ep = b.close.asof(r.te - pd.Timedelta('1min'))
        up = w.high.values[i] / ep - 1; Sp = r.S0 * (1 + up)
        T0 = max(((r.exp + pd.Timedelta('16h')) - r.te).total_seconds() / 3.1536e7, 1e-5); Tp = max(((r.exp + pd.Timedelta('16h')) - tp).total_seconds() / 3.1536e7, 1e-5)
        en = bs(r.S0, r.K, T0, r.iv) * (1 + r.spread) + .0065; pv = bs(Sp, r.K, Tp, r.iv) * (1 - r.spread) - .0065
        out.append(dict(var=r.var, tk=tk, te=r.te, up=up, h_peak=(tp - r.te).total_seconds() / 3600, ret_peak=pv / en - 1, ret_c=r.ret_c, sameday_peak=tp.normalize() == r.te.normalize()))
D = pd.DataFrame(out)
for vn, g in D.groupby('var'):
    print(f"{vn} TOP flips n {len(g)} | stock peak before the exit: median {g.up.median():+.2%}, >= +2% {(g.up >= .02).mean():.0%}, >= +4% {(g.up >= .04).mean():.0%} | hours to the peak: median {g.h_peak.median():.1f}, peak same day {g.sameday_peak.mean():.0%}")
    print(f"   option at the PEAK (upper bound, entry IV): mean {g.ret_peak.mean():+.0%} median {g.ret_peak.median():+.0%} | at the VECTOR EXIT (conservative): mean {g.ret_c.mean():+.0%} median {g.ret_c.median():+.0%}")
    for lo, hi in ((0, .01), (.01, .02), (.02, .04), (.04, 1)):
        x = g[(g.up >= lo) & (g.up < hi)]; print(f"   peak {lo:.0%}-{hi:.0%}: n {len(x)} hours to peak {x.h_peak.median():.1f}, option at peak {x.ret_peak.median():+.0%}, at exit {x.ret_c.median():+.0%}")
