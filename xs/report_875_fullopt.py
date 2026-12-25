"""875: options features for all 54 large caps (opt_feat_seed): per-trade tables and book orderings (IDEOLOGY 875)."""
import sys, glob, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
O = []
for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv'):
    x = pd.read_csv(f, parse_dates=['date']).sort_values('date'); x['tk'] = f.split('/')[-1][:-4]
    for c in ('pc_vol', 'skew', 'charm'):
        s = x[c] if c != 'pc_vol' else np.log(x[c].clip(lower=.01))
        x[c[:3].upper() + 'P'] = s.rolling(252, min_periods=120).apply(lambda w: (w[:-1] < w[-1]).mean() if np.isfinite(w[-1]) else np.nan, raw=True)
    x['dSKW5'] = x['skew'].diff(5); O.append(x)
O = pd.concat(O); O = O.rename(columns={'PC_P': 'PCVP', 'SKEP': 'SKWP', 'CHAP': 'CHMP'})
FE = ['PCVP', 'SKWP', 'CHMP', 'dSKW5']; O['kd'] = O.date.astype('datetime64[ns]'); O = O.sort_values('kd')
print('coverage (non-missing share):', O[FE].notna().mean().round(2).to_dict(), '| names with skew', O[O['skew'].notna()].tk.nunique(), 'with pc_vol', O[O['pc_vol'].notna()].tk.nunique())
def attach(Z, tcol):
    Z = Z.copy(); Z['_r'] = np.arange(len(Z)); Z['d0'] = pd.to_datetime(Z[tcol]).dt.normalize().astype('datetime64[ns]')
    M = pd.merge_asof(Z.sort_values('d0'), O[['tk', 'kd'] + FE], left_on='d0', right_on='kd', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('_r')
    for c in FE: Z[c] = M[c].values
    return Z
def table(nm, Z, col, v):
    Z = Z.dropna(subset=[col]).copy(); Z['yr'] = Z.d0.dt.year; Z['q'] = Z.groupby('yr')[col].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False))
    m = Z.groupby('q')[v].mean(); hi, lo = Z[Z.q == 4].groupby('yr')[v].mean(), Z[Z.q == 0].groupby('yr')[v].mean(); yrs = sorted(Z.yr.unique())
    tr = Z.yr.between(2019, 2021)
    print(f"   {nm:24s} {col:6s} fifths (low..high) {' '.join(f'{x:+.2%}' for x in m.values)} | high > low {sum(hi.get(y, -9) > lo.get(y, 9) for y in yrs)}/{len(yrs)} yrs"
          f" | train {Z[tr & (Z.q == 4)][v].mean():+.2%} vs {Z[tr & (Z.q == 0)][v].mean():+.2%}, test {Z[~tr & (Z.q == 4)][v].mean():+.2%} vs {Z[~tr & (Z.q == 0)][v].mean():+.2%} | n {len(Z):,}")
C = pd.read_pickle('/home/claude/data833/c851.pkl').reset_index(drop=True); C = attach(C, 'entry')
print(f"\nbook candidates with options rows: {C.PCVP.notna().mean():.0%} (pc_vol), {C.SKWP.notna().mean():.0%} (skew)")
print("(1) per trade by fifth")
for c in FE: table('book candidates', C, c, 'ret')
for book, tf in (('lc', '15m'), ('lc', '1h')):
    Z = attach(pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')), 't')
    for c in FE: table(f'{book} {tf} all flips', Z, c, 'net')
# (2) book orderings
def tpct(col):
    o = np.argsort(C.entry.values, kind='stable'); t = C.entry.values[o]; v = C[col].values[o]; out = np.full(len(C), .5)
    for j in range(len(o)):
        lo = np.searchsorted(t, t[j] - np.timedelta64(365, 'D')); h = v[lo:j]; h = h[np.isfinite(h)]
        if len(h) >= 100 and np.isfinite(v[j]): out[o[j]] = (h < v[j]).mean()
    return out
P = {c: tpct(c) for c in ['RATIO'] + FE}
C['R0'] = C.RATIO; C['R5'] = P['RATIO'] + P['PCVP']; C['R6'] = P['RATIO'] + P['SKWP']; C['R7'] = P['RATIO'] + (1 - P['dSKW5']); C['R8'] = P['RATIO'] + P['PCVP'] + (1 - P['dSKW5'])
X = np.c_[P['RATIO'], P['PCVP'], P['SKWP'], P['CHMP'], P['dSKW5']]; y = C.ret.clip(C.ret.quantile(.01), C.ret.quantile(.99)).values; C['R9'] = np.nan
for m in pd.date_range(C.entry.min().to_period('M').to_timestamp(), C.entry.max(), freq='MS'):
    tb = ((C.entry >= m) & (C.entry < m + pd.offsets.MonthBegin(1))).values; tr = ((C.exit < m) & (C.entry >= m - pd.DateOffset(months=24))).values
    if not tb.any(): continue
    if tr.sum() < 500: C.loc[tb, 'R9'] = C.loc[tb, 'R0'].rank(pct=True); continue
    A = np.c_[np.ones(tr.sum()), X[tr]]; b = np.linalg.solve(A.T @ A + 5 * np.eye(A.shape[1]), A.T @ y[tr]); C.loc[tb, 'R9'] = np.c_[np.ones(tb.sum()), X[tb]] @ b
src = open('xs/report_873_rank.py').read(); exec(src[src.index('bd = pd.bdate_range'):src.index('base, tk0, ct0')])
base, tk0, _ = book(C, 'R0'); dd0, _ = mtm(C.loc[tk0]); print("\n(2) BOOK same-bar orderings"); print(fmt('R0 options ratio (live)', base, len(tk0)) + f" | DD marked daily {dd0:6.1%} | " + ' '.join(f"{e} {ec(base, a, b):+.1%}" for e, (a, b) in E3))
for key, nm in (('R5', 'R5 ratio + put-heavy volume'), ('R6', 'R6 ratio + put-skewed'), ('R7', 'R7 ratio + call-ward skew change'), ('R8', 'R8 ratio + put-heavy + call-ward change'), ('R9', 'R9 rolling ridge (ratio + options)')):
    r, tk_, _ = book(C, key); ok, ne, pv = verdict(r, base, bd); dd, _ = mtm(C.loc[tk_])
    print(fmt(nm, r, len(tk_)) + f" | DD marked daily {dd:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3) + f" | eras {ne}/3 P {pv:.0%} -> {'PASS' if ok else 'fail'}")
