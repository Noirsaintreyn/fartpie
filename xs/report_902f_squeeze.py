# 902 T6: short squeeze fuel (FINRA consolidated short interest, days to cover) on sc; SQZ flag.
import sys; sys.path.insert(0, '/home/claude/fartpie/xs')
import pandas as pd, numpy as np
from lib902 import bulls, overlay, tstat, A0
SI = pd.read_pickle('/home/claude/data902/finra_si.pkl'); P = pd.read_pickle('/home/claude/data902/daily.pkl')
iwm = P['IWM'].Close; days = iwm.index
SC = sorted(A0[A0.book == 'sc'].tk.unique())
Z = pd.concat([v for k, v in SI.items() if k in SC and len(v)], ignore_index=True)
Z['sd'] = pd.to_datetime(Z.settlementDate); Z = Z[Z.sd >= '2018-01-01']
Z['dtc'] = Z.currentShortPositionQuantity / Z.averageDailyVolumeQuantity.replace(0, np.nan)
Z['known'] = Z.sd + pd.offsets.BDay(9)                    # FINRA publishes ~7 business days after settlement; 9 to be safe
Z['q'] = Z.groupby('sd').dtc.rank(pct=True); Z['top'] = Z.q >= .8
print(f'FINRA short interest: {Z.symbolCode.nunique()} sc names, {Z.sd.nunique()} reports {Z.sd.min().date()}..{Z.sd.max().date()}')
rows = []
for _, r in Z.iterrows():
    if r.symbolCode not in P: continue
    i = days.searchsorted(r.known)
    if i + 10 >= len(days): continue
    c = P[r.symbolCode].Close.reindex(days)
    a, b = c.iloc[i], c.iloc[i + 10]
    if not (a > 0 and b > 0): continue
    rows.append(dict(tk=r.symbolCode, sd=r.sd, yr=r.sd.year, top=r.top, x10=(b / a - 1) - (iwm.iloc[i + 10] / iwm.iloc[i] - 1)))
X = pd.DataFrame(rows)
print('T6 raw: next 10 sessions after publication, minus IWM (%), top fifth days-to-cover vs rest (sc names are today\'s names: survivorship before 2024)')
print(X.groupby(['yr', 'top']).x10.agg(['count', lambda v: v.mean() * 100, lambda v: v.median() * 100]).round(2).unstack().to_string())
for p, g in [('2018-23', X[X.yr <= 2023]), ('2024-25', X[X.yr.between(2024, 2025)]), ('2026', X[X.yr == 2026])]:
    print(p, 'top', round(g[g.top].x10.mean() * 100, 2), 'rest', round(g[~g.top].x10.mean() * 100, 2), 't(top-rest)', round(tstat(g[g.top].x10) if len(g[g.top]) else np.nan, 2))
B = bulls(); B = B[B.book == 'sc'].copy()
K = Z[['symbolCode', 'known', 'top', 'q']].sort_values('known').rename(columns={'symbolCode': 'tk'}); K['known'] = K.known.astype('datetime64[ns]'); B['t'] = B.t.astype('datetime64[ns]')
B = pd.merge_asof(B.sort_values('t'), K, left_on='t', right_on='known', by='tk', direction='backward')
B['SQZ'] = B.top.fillna(False).astype(bool)
print('\nSQZ (bull flip on a name in the top fifth of days to cover, latest published report):'); R = overlay(B, B.SQZ, 'SQZ')
B['SQL'] = (B.q <= .2).fillna(False)
print('\ncontext: bottom fifth days to cover (least shorted):'); overlay(B, B.SQL, 'SQLOW', by_era=False)
pd.to_pickle(dict(X=X, Z=Z, B=B[['t', 'tk', 'tf', 'net', 'SQZ', 'q']]), '/home/claude/data902/r902f.pkl')
