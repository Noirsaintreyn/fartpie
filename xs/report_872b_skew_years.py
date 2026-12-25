"""872b: dRR5 (5-day skew change into the flip) by year: lc 15m / 1h flips and the large-cap book candidates."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
K = pd.read_pickle('/home/claude/data867/skew872.pkl'); K = K[K.ATM.between(.03, 3)].copy(); K['dRR5'] = K.groupby('tk').RR25.diff(5)
Ks = K.rename(columns={'day': 'kd'}); Ks['kd'] = pd.to_datetime(Ks.kd).astype('datetime64[ns]'); Ks = Ks.sort_values('kd')
def attach(Z, tcol):
    Z = Z[Z.tk.isin(K.tk.unique())].copy(); Z['d0'] = pd.to_datetime(Z[tcol]).dt.normalize().astype('datetime64[ns]'); Z = Z.sort_values('d0')
    return pd.merge_asof(Z, Ks[['tk', 'kd', 'dRR5', 'RR25']], left_on='d0', right_on='kd', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).dropna(subset=['dRR5'])
sets = []
for book, tf in (('lc', '15m'), ('lc', '1h')):
    Z = attach(pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')), 't'); sets += [(f'{book} {tf} all flips', Z, 'net'), (f'{book} {tf} top fifth', Z[Z.top], 'net')]
C = attach(pd.read_pickle('/home/claude/data833/c851.pkl'), 'entry'); sets.append(('large-cap book candidates', C, 'ret'))
for nm, Z, v in sets:
    Z = Z.copy(); Z['yr'] = Z.d0.dt.year; Z['q'] = Z.groupby('yr').dRR5.transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False))
    hi, lo, mid = Z[Z.q == 4].groupby('yr')[v].mean(), Z[Z.q == 0].groupby('yr')[v].mean(), Z[Z.q.between(1, 3)].groupby('yr')[v].mean()
    yrs = sorted(Z.yr.unique()); split = lambda a, b: (Z[(Z.q == 4) & Z.yr.between(a, b)][v].mean(), Z[(Z.q == 0) & Z.yr.between(a, b)][v].mean())
    tr, te = split(2019, 2021), (Z[(Z.q == 4) & ~Z.yr.between(2019, 2021)][v].mean(), Z[(Z.q == 0) & ~Z.yr.between(2019, 2021)][v].mean())
    print(f"{nm:28s} n {len(Z):6,} | call-ward fifth {Z[Z.q == 4][v].mean():+.2%} | middle {Z[Z.q.between(1, 3)][v].mean():+.2%} | put-ward fifth {Z[Z.q == 0][v].mean():+.2%} | call > put in {sum(hi.get(y, -9) > lo.get(y, 9) for y in yrs)}/{len(yrs)} yrs"
          f" | train 19-21 {tr[0]:+.2%} vs {tr[1]:+.2%}, test {te[0]:+.2%} vs {te[1]:+.2%} | " + ' '.join(f"{y} {hi.get(y, np.nan) - lo.get(y, np.nan):+.2%}" for y in yrs))
