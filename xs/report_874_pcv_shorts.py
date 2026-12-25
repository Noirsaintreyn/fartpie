"""874: put/call volume (PCV) for longs and as a book ranker; option skew / PCV for SHORT bear flips (IDEOLOGY 874)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
K = pd.read_pickle('/home/claude/data867/skew872.pkl'); K = K[K.ATM.between(.03, 3)].copy(); K['dRR5'] = K.groupby('tk').RR25.diff(5)
K['lpcv'] = np.log(((1 - K.CSH) / K.CSH.clip(lower=.01)).clip(.05, 20)); K['PCVZ'] = K.groupby('tk').lpcv.transform(lambda s: (s - s.rolling(60, min_periods=30).mean()) / s.rolling(60, min_periods=30).std())
Ks = K.rename(columns={'day': 'kd'}); Ks['kd'] = pd.to_datetime(Ks.kd).astype('datetime64[ns]'); Ks = Ks.sort_values('kd')
def attach(Z, tcol):
    Z = Z[Z.tk.isin(K.tk.unique())].copy(); Z['d0'] = pd.to_datetime(Z[tcol]).dt.normalize().astype('datetime64[ns]'); Z = Z.sort_values('d0')
    return pd.merge_asof(Z, Ks[['tk', 'kd', 'dRR5', 'PCVZ']], left_on='d0', right_on='kd', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D'))
def table(nm, Z, col, v, lab):
    Z = Z.dropna(subset=[col]).copy(); Z['yr'] = Z.d0.dt.year; Z['q'] = Z.groupby('yr')[col].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False))
    m = Z.groupby('q')[v].mean(); hi, lo = Z[Z.q == 4].groupby('yr')[v].mean(), Z[Z.q == 0].groupby('yr')[v].mean(); yrs = sorted(Z.yr.unique())
    print(f"   {nm:26s} by {lab} fifth (low..high): {' '.join(f'{x:+.2%}' for x in m.values)} | high > low {sum(hi.get(y, -9) > lo.get(y, 9) for y in yrs)}/{len(yrs)} yrs | n {len(Z):,} | "
          + ' '.join(f"{y} {hi.get(y, np.nan) - lo.get(y, np.nan):+.2%}" for y in yrs))
print("(1) LONGS by put/call volume z (high = put-heavy) and, for reference, skew change")
C = attach(pd.read_pickle('/home/claude/data833/c851.pkl'), 'entry'); table('large-cap book candidates', C, 'PCVZ', 'ret', 'PCVZ')
for book, tf in (('lc', '15m'), ('lc', '1h')):
    Z = attach(pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')), 't'); table(f'{book} {tf} all flips', Z, 'PCVZ', 'net', 'PCVZ'); table(f'{book} {tf} top fifth', Z[Z.top], 'PCVZ', 'net', 'PCVZ')
print("\n(2) SHORTS: bear flips, short P&L to the vector exit after 2 bp (dRR5 low = skew moved to puts = options agree; PCVZ high = put-heavy = options agree)")
A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']
for tf in ('15m', '1h'):
    S = A[(A.book == 'lc') & (A.tf == tf) & (A.side == -1)].copy(); S['net'] = S.pnl - .0002; S = attach(S, 't')
    print(f"  lc {tf} bear flips: all {S.net.mean():+.2%} (n {len(S):,})"); table(f'lc {tf} shorts', S, 'dRR5', 'net', 'dRR5'); table(f'lc {tf} shorts', S, 'PCVZ', 'net', 'PCVZ')
    both = S[(S.dRR5 <= S.groupby(S.d0.dt.year).dRR5.transform(lambda s: s.quantile(.2))) & (S.PCVZ >= S.groupby(S.d0.dt.year).PCVZ.transform(lambda s: s.quantile(.8)))]
    print(f"   both agree (put-ward skew AND put-heavy volume): {both.net.mean():+.2%} (n {len(both)}) | by year " + ' '.join(f"{y} {g.net.mean():+.2%}" for y, g in both.groupby(both.d0.dt.year)))
# book orderings with PCV
C = pd.read_pickle('/home/claude/data833/c851.pkl').reset_index(drop=True); C['row'] = np.arange(len(C)); M = attach(C, 'entry').sort_values('row'); C['PCVZ'] = M.set_index('row').PCVZ.reindex(C.row).values
exec(open('xs/report_873_rank.py').read().split("def tpct(col):")[1].split("P = {c:")[0].join(["def tpct(col):", ""]))
pr, pp = tpct('RATIO'), tpct('PCVZ'); C['R0'] = C.RATIO; C['R4a'] = pr + (1 - pp); C['R4b'] = pr + pp
src = open('xs/report_873_rank.py').read(); exec(src[src.index('bd = pd.bdate_range'):src.index('base, tk0, ct0')])
base, tk0, _ = book(C, 'R0'); print("\n(3) BOOK orderings with PCV"); print(fmt('R0 options ratio (live)', base, len(tk0)))
for key, nm in (('R4a', 'R4a ratio + call-heavy first'), ('R4b', 'R4b ratio + put-heavy first')):
    r, tk_, _ = book(C, key); ok, ne, pv = verdict(r, base, bd); dd, _ = mtm(C.loc[tk_]); print(fmt(nm, r, len(tk_)) + f" | DD marked daily {dd:6.1%} | eras {ne}/3 P {pv:.0%} -> {'PASS' if ok else 'fail'}")
