"""877: bad-print cleaner for the 15m bars. A bar whose open or close is > 1.5x away from the centered 9-bar median close is a bad print (CRWD May 2026 bars at 1/4 price,
CMG Jun 3 2024 at 1/3): its OHLC is replaced by the previous good close. glitch_mask(H) marks the bad bars so candidates whose hold touches one can be dropped from every book."""
import numpy as np, pandas as pd
from report_707_learner_largecap import bars15 as _bars15
def glitch_mask(H):
    m = H.close.rolling(9, center=True, min_periods=3).median()
    return ((np.log(H.close / m)).abs() > np.log(1.5)) | ((np.log(H.open / m)).abs() > np.log(1.5))
def bars15c(f):
    H = _bars15(f).copy(); bad = glitch_mask(H)
    if bad.any():
        H.loc[bad, ['open', 'high', 'low', 'close']] = np.nan; H['close'] = H.close.ffill()
        for c in ['open', 'high', 'low']: H[c] = H[c].fillna(H.close)
    H.attrs['bad'] = bad.values; return H
def flag_candidates(C, files):
    g = np.zeros(len(C), bool)
    for f in files:
        tk = f.split('/')[-1].split('_15m')[0]; idx = np.where(C.tk.values == tk)[0]
        if not len(idx): continue
        H = _bars15(f); bad = glitch_mask(H).values
        if not bad.any(): continue
        t = H.index.values; cb = np.r_[0, np.cumsum(bad)]
        for i in idx:
            a = np.searchsorted(t, np.datetime64(C.entry.iat[i]) - np.timedelta64(15, 'm'), 'left'); b = np.searchsorted(t, np.datetime64(C.exit.iat[i]), 'right')
            g[i] = cb[min(b, len(bad))] - cb[min(a, len(bad))] > 0
    return g
