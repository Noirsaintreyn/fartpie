"""Dec 17 2026: sub-$5 daily flips (772 rebuild, today's list = survivorship) by the 757 macro mix and intensity, for the market read's 'books in this regime'.
Adds combo_small / intensity_small to live_data/overlay_stats.json (mean, win, n; macro state at the prior close)."""
import json, numpy as np, pandas as pd, sys
sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
A = pd.read_pickle('/home/claude/data772/flips772.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R']
REF = json.load(open('/home/claude/wt_main/daily_base5_ref.json')); G = A[A.sc >= REF['cut']]
def prior(s, ts):
    ix = s.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
S = json.load(open('/home/claude/wt_main/live_data/overlay_stats.json'))
for nm, X in (('small_all', A), ('small_bot', G)):
    X = X.copy()
    for c in ('RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK'): X[c] = prior(R[c].dropna(), X.d.values)
    X = X.dropna(subset=['RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK'])
    X['key'] = [f"{int(a)}{int(b)}{int(c)}{int(d)}" for a, b, c, d in X[['RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK']].values]; X['inten'] = X[['RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK']].sum(axis=1).astype(int)
    st = lambda x: dict(mean=round(float(x.ret.mean()) * 100, 2), win=round(float((x.ret > 0).mean()) * 100), n=int(len(x)))
    S['combo_' + nm] = {k: st(g) for k, g in X.groupby('key')}; S['intensity_' + nm] = {str(k): st(g) for k, g in X.groupby('inten')}; S[nm + '_all'] = st(X)
    print(nm, len(X), S['intensity_' + nm])
json.dump(S, open('/home/claude/wt_main/live_data/overlay_stats.json', 'w'), indent=1)
