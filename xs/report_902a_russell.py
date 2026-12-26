# 902 T1: Russell reconstitution adds (FTSE Russell lists 2023-Dec 2026), raw run-up/giveback vs IWM and RUSH/RUSA flags on sc bull flips.
import sys; sys.path.insert(0, '/home/claude/fartpie/xs')
import pandas as pd, numpy as np
from lib902 import bulls, overlay, tstat, verdict
F = pd.read_pickle('/home/claude/data902/russell_adds.pkl'); P = pd.read_pickle('/home/claude/data902/daily.pkl')
iwm = P['IWM']; days = iwm.index
def nxt(d, k=0):
    i = days.searchsorted(d, side='right') if k >= 0 else days.searchsorted(d)
    return i
rows = []
for _, r in F.iterrows():
    if r.tk not in P: continue
    z = P[r.tk].reindex(days)
    i0 = days.searchsorted(r.first_seen, side='right')        # lists post after 6pm -> first fill next session open
    ie = days.searchsorted(r.eff, side='left')                # recon close
    if i0 >= len(days) or ie >= len(days) or days[ie] != r.eff: continue
    def ret(a, b, s, fa='Open'):
        if b >= len(days): return np.nan
        x0 = s[fa].iloc[a] if fa == 'Open' else s.Close.iloc[a]; x1 = s.Close.iloc[b]
        return x1 / x0 - 1 if x0 > 0 else np.nan
    run = ret(i0, ie, z) - ret(i0, ie, iwm.reindex(days))
    g5 = ret(ie, ie + 5, z, 'Close') - ret(ie, ie + 5, iwm.reindex(days), 'Close')
    g20 = ret(ie, ie + 20, z, 'Close') - ret(ie, ie + 20, iwm.reindex(days), 'Close')
    rows.append(dict(recon=r.recon, tk=r.tk, idx=r.idx, run=run, g5=g5, g20=g20))
X = pd.DataFrame(rows)
print('T1 raw: Russell adds minus IWM (%, mean / median / t), by recon')
for c in ['run', 'g5', 'g20']:
    s = X.groupby('recon')[c].agg(n='count', mean=lambda v: v.mean() * 100, med=lambda v: v.median() * 100, t=tstat)
    print(c, '\n', s.round(2).to_string())
print('by index (r3000 vs micro):', X.groupby('idx')[['run', 'g5', 'g20']].mean().mul(100).round(2).to_dict('index'))
# ---- flags on sc bull flips
B = bulls(); B = B[B.book == 'sc'].copy()
B['RUSH'] = False; B['RUSA'] = False
for _, r in F.iterrows():
    m = B.tk == r.tk
    if not m.any(): continue
    a = days[min(days.searchsorted(r.first_seen, side='right'), len(days) - 1)]
    ie = days.searchsorted(r.eff, side='left'); e20 = days[min(ie + 20, len(days) - 1)] if ie + 20 < len(days) else r.eff + pd.Timedelta(days=30)
    B.loc[m & (B.d >= a) & (B.d <= r.eff), 'RUSH'] = True
    B.loc[m & (B.d > r.eff) & (B.d <= e20), 'RUSA'] = True
print('\nRUSH (bull flip on an add between first list and recon day):'); R1 = overlay(B, B.RUSH, 'RUSH')
print('\nRUSA (bull flip on an add in the 20 sessions after recon) - an avoid flag, so it passes if diff < 0 in both halves:'); R2 = overlay(B, B.RUSA, 'RUSA')
print('\nverdict RUSH', verdict(R1)); print('verdict RUSA (as avoid)', {k: (len(g[g.half != 'ALL']) >= 2 and (g[g.half != 'ALL'].n_on >= 30).all() and (g[g.half != 'ALL'].diff_bp < 0).all()) for k, g in R2.groupby(['book', 'tf'])})
pd.to_pickle(dict(X=X, B=B[['t', 'tk', 'tf', 'net', 'RUSH', 'RUSA']]), '/home/claude/data902/r902a.pkl')
