"""873: rank same-bar candidates by options ratio + skew change + IV (no skips); book verdict + marked-to-market drawdown (IDEOLOGY 873)."""
import sys, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
S6 = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
K = pd.read_pickle('/home/claude/data867/skew872.pkl'); K = K[K.ATM.between(.03, 3)].copy()
K['dRR5'] = K.groupby('tk').RR25.diff(5); K['dATM5'] = K.groupby('tk').ATM.transform(lambda s: np.log(s / s.shift(5)))
K['RRZ'] = K.groupby('tk').RR25.transform(lambda s: (s - s.rolling(252, min_periods=120).mean()) / s.rolling(252, min_periods=120).std())
K['IVZ'] = K.groupby('tk').ATM.transform(lambda s: (s - s.rolling(252, min_periods=120).mean()) / s.rolling(252, min_periods=120).std())
D6 = pd.read_pickle(S6 + 'daily660.pkl')
rv = {}
for tk in K.tk.unique():
    if tk in D6:
        z = D6[tk].rename(columns=str.lower); z.index = pd.to_datetime(z.index); rv[tk] = np.log(z.close / z.close.shift(1)).rolling(20).std() * np.sqrt(252)
K['RV20'] = [rv[t].asof(d) if t in rv and d >= rv[t].index[0] else np.nan for t, d in zip(K.tk, pd.to_datetime(K.day))]; K['IVRV'] = K.ATM / K.RV20
Ks = K.rename(columns={'day': 'kd'}); Ks['kd'] = pd.to_datetime(Ks.kd).astype('datetime64[ns]'); Ks = Ks.sort_values('kd')
C = pd.read_pickle('/home/claude/data833/c851.pkl').reset_index(drop=True); C['row'] = np.arange(len(C)); C['d0'] = C.entry.dt.normalize().astype('datetime64[ns]')
FE = ['dRR5', 'RRZ', 'dATM5', 'IVRV', 'IVZ']
M = pd.merge_asof(C.sort_values('d0'), Ks[['tk', 'kd'] + FE], left_on='d0', right_on='kd', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('row')
for c in FE: C[c] = M[c].values
print(f"candidates {len(C):,}; with option chains {C.dRR5.notna().mean():.0%} ({C[C.dRR5.notna()].tk.nunique()} names)")
def tpct(col):                                                          # trailing 12-month percentile (no look-ahead); neutral 0.5 when missing
    o = np.argsort(C.entry.values, kind='stable'); t = C.entry.values[o]; v = C[col].values[o]; out = np.full(len(C), .5)
    for j in range(len(o)):
        lo = np.searchsorted(t, t[j] - np.timedelta64(365, 'D')); h = v[lo:j]; h = h[np.isfinite(h)]
        if len(h) >= 100 and np.isfinite(v[j]): out[o[j]] = (h < v[j]).mean()
    return out
P = {c: tpct(c) for c in ['RATIO'] + FE}
C['R0'] = C.RATIO; C['R1'] = P['RATIO'] + P['dRR5']; C['R2'] = P['RATIO'] + P['dRR5'] - P['dATM5']
# R3 rolling ridge on trade return (prior 24 months of exited candidates)
X = np.c_[P['RATIO'], P['dRR5'], P['RRZ'], P['dATM5'], P['IVRV'], P['IVZ']]; y = C.ret.clip(C.ret.quantile(.01), C.ret.quantile(.99)).values; C['R3'] = np.nan
for m in pd.date_range(C.entry.min().to_period('M').to_timestamp(), C.entry.max(), freq='MS'):
    tb = ((C.entry >= m) & (C.entry < m + pd.offsets.MonthBegin(1))).values; tr = ((C.exit < m) & (C.entry >= m - pd.DateOffset(months=24))).values
    if not tb.any(): continue
    if tr.sum() < 500: C.loc[tb, 'R3'] = C.loc[tb, 'R0'].rank(pct=True); continue
    A = np.c_[np.ones(tr.sum()), X[tr]]; b = np.linalg.solve(A.T @ A + 5 * np.eye(A.shape[1]), A.T @ y[tr]); C.loc[tb, 'R3'] = np.c_[np.ones(tb.sum()), X[tb]] @ b
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(Y, key):
    Y = Y.assign(k=-Y[key]).sort_values(['entry', 'k', 'h1', 'tk'], kind='stable')
    op, pend, real, hist, pnl, took, contested = [], [], [0.0], [], {}, [], 0; last_e = None
    for ix, e, x, r, tk in zip(Y.index, Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / 6); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t_, h in hist if t_ < t0]; win = [h for t_, h in hist if t_ >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k in op):
            if len(op) >= 6 and e == last_e: contested += 1
            continue
        op.append((x, tk)); pend.append((x, r)); took.append(ix); last_e = e; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / 6
    return pd.Series(pnl).reindex(bd).fillna(0.0), took, contested
bars = {}
for f in glob.glob('/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/*_15m_*.parquet'):
    tk = f.split('/')[-1].split('_15m')[0]
    if tk in set(C.tk): bars[tk] = bars15(f)
def mtm(rows):
    pnl = pd.Series(0.0, index=bd)
    for r in rows.itertuples():
        H = bars[r.tk]; e, x = pd.Timestamp(r.entry), pd.Timestamp(r.exit); k0 = H.index.searchsorted(e - pd.Timedelta('15min')); kx = H.index.searchsorted(x)
        if kx >= len(H) or k0 >= len(H): continue
        p0 = H.close.iat[k0] if H.index[k0] == e - pd.Timedelta('15min') else H.open.iat[k0] if H.index[k0] == e else np.nan
        if not p0 == p0: continue
        seg = H.iloc[k0:kx]; dc = seg.groupby(seg.index.normalize()).close.last(); xd = H.index[kx].normalize(); path = (dc / p0)[lambda s: s.index < xd]; path[xd] = H.open.iat[kx] / p0 - .0002
        inc = path.diff(); inc.iloc[0] = path.iloc[0] - 1; inc = inc[inc.index.isin(bd)]; pnl.loc[inc.index] += inc.values / 6
    nav = (1 + pnl).cumprod(); return (nav / nav.cummax() - 1).min(), nav.iloc[-1] ** (252 / len(pnl)) - 1
def fmt(nm, r, n): c = mstats(r); return f"  {nm:52s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD exit-only {c[2]:6.1%}"
base, tk0, ct0 = book(C, 'R0'); dd0, cg0 = mtm(C.loc[tk0])
print(fmt('R0 options ratio (live)', base, len(tk0)) + f" | DD marked daily {dd0:6.1%} | " + ' '.join(f"{e} {ec(base, a, b):+.1%}" for e, (a, b) in E3) + f" | same-bar contests lost {ct0:,}")
for key, nm in (('R1', 'R1 ratio + skew change'), ('R2', 'R2 ratio + skew change - IV rising'), ('R3', 'R3 rolling model (ratio, skew, IV)')):
    r, tk_, ct = book(C, key); ok, ne, pv = verdict(r, base, bd); dd, cg = mtm(C.loc[tk_]); same = len(set(tk_) & set(tk0)) / len(tk0)
    print(fmt(nm, r, len(tk_)) + f" | DD marked daily {dd:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3) + f" | eras {ne}/3 P {pv:.0%} -> {'PASS' if ok else 'fail'} | {same:.0%} same trades")
