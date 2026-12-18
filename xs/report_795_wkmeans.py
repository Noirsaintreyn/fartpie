"""795: per-stock Wasserstein k-means regimes (Horvath-Issa-Muguruza 2021), lookback regime scoring, regime-routed lookback models, and a grade part. Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
H1, K = 20, 3
C = pd.read_pickle('/home/claude/data772/c788.pkl').sort_values('entry').reset_index(drop=True)
RAW = pd.read_pickle(SP + 'daily660.pkl')
def wk_fit(W, k=K, it=30, seed=7):
    rng = np.random.default_rng(seed); cen = W[rng.choice(len(W), k, replace=False)]
    for _ in range(it):
        d = np.abs(W[:, None, :] - cen[None, :, :]).mean(axis=2); lab = d.argmin(1)
        new = np.array([np.median(W[lab == j], axis=0) if (lab == j).any() else cen[j] for j in range(k)])
        if np.allclose(new, cen): break
        cen = new
    return cen[np.argsort(cen.std(axis=1))]                                   # CALM / MID / STRESSED by spread
REG = {}
for tk in sorted(C.tk.unique()):
    if tk not in RAW: continue
    z = clean(RAW[tk]); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]; r = np.log(z.close).diff().dropna()
    if len(r) < 800: continue
    Wall = np.sort(np.lib.stride_tricks.sliding_window_view(r.values, H1), axis=1); end = r.index[H1 - 1:]
    lab = pd.Series(np.nan, index=end)
    for m0 in pd.date_range('2018-12-01', end.max(), freq='MS'):
        tr = (end < m0) & (end >= m0 - pd.DateOffset(years=3))
        if tr.sum() < 300: continue
        cen = wk_fit(Wall[tr]); nx = (end >= m0) & (end < m0 + pd.offsets.MonthBegin(1))
        if nx.any(): lab[nx] = np.abs(Wall[nx][:, None, :] - cen[None, :, :]).mean(axis=2).argmin(1)
    REG[tk] = lab
def prior(s, ts):
    s = s.dropna(); k = s.index.searchsorted(pd.DatetimeIndex(ts).normalize(), side='left') - 1; return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
C['WK'] = np.nan
for tk, g in C.groupby('tk'):
    if tk in REG: C.loc[g.index, 'WK'] = prior(REG[tk], g.entry.values)
NM = {0: 'CALM', 1: 'MID', 2: 'STRESSED'}; yr = C.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
print(f"795: {len(C)} candidates, WK regime known for {C.WK.notna().mean():.0%}; shares " + ', '.join(f"{NM[k]} {(C.WK == k).mean():.0%}" for k in range(3)))
def st(x): return f"{x.ret.mean()*100:+.2f}% w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
for lab, X in (('cand', C), ('taken', C[C.TOOK])):
    xy = X.entry.dt.year; print(f"\n  {lab} by the stock's WK regime")
    for k in range(3): print(f"   {NM[k]:9s} " + ' | '.join(f"{en} {st(X[(X.WK == k) & xy.between(a, b)])}" for en, a, b in ERAS))
# ---- lookbacks (point in time, weekly)
FEATS = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL', 'NORATEVOL', 'NODISCOUNT', 'DISPLOW', 'HYIEF', 'BRKHI', 'VIXTS', 'CRTIGHT', 'NOEVENT', 'HARREL', 'BONDW', 'GRADE',
         'ATRP15', 'RVOL15', 'HARX', 'YZ', 'FG', 'RATIO', 'h1', 'D9', 'D20', 'AB20', 'AB200', 'VH', 'AH26', 'AH130', 'DL26', 'P0', 'P1', 'P2', 'HSPY', 'HSTK', 'PEER']
C['h1'] = C.h1.astype(float); C['WIN'] = (C.ret > 0).astype(int)
for k in range(3): C[f'WK{k}'] = (C.WK == k).astype(float)
ex_order = C.sort_values('exit').index.values; ex_t = C.exit.values[ex_order]
weeks = pd.date_range(C.entry.min().normalize() - pd.Timedelta(days=C.entry.min().weekday()), C.entry.max(), freq='W-MON')
SC = {m: pd.Series(np.nan, index=C.index) for m in ('LB-REGIME', 'STATE-300-WK', 'LOGIT-300+WK')}
def fitlog(W, X, cols):
    med = W[cols].median(); A = W[cols].fillna(med); mu, sd = A.mean(), A.std().replace(0, 1)
    if W.WIN.nunique() < 2: return None
    m = LogisticRegression(C=1.0, max_iter=1000).fit(((A - mu) / sd).values, W.WIN.values); return m.predict_proba(((X[cols].fillna(med) - mu) / sd).values)[:, 1]
for w in weeks:
    nxt = C.index[(C.entry >= w) & (C.entry < w + pd.Timedelta(days=7))]; done = ex_order[ex_t < np.datetime64(w)]
    if not len(nxt) or len(done) < 300: continue
    D = C.loc[done]; X = C.loc[nxt]
    for k in range(3):
        ix = X.index[X.WK == k]; Dk = D[D.WK == k].iloc[-300:]
        if len(ix) and len(Dk) >= 50: SC['LB-REGIME'][ix] = Dk.ret.mean()
        if len(ix) and len(Dk) >= 100:
            p = fitlog(Dk, C.loc[ix], FEATS)
            if p is not None: SC['STATE-300-WK'][ix] = p
    p = fitlog(D.iloc[-300:], X, FEATS + ['WK0', 'WK1', 'WK2'])
    if p is not None: SC['LOGIT-300+WK'][nxt] = p
for m_, s_ in SC.items(): C[m_] = s_
for m_ in SC:
    print(f"\n  {m_}")
    for lab, X in (('cand', C), ('taken', C[C.TOOK])):
        out = []
        for en, a, b in ERAS:
            s = X[X.entry.dt.year.between(a, b) & X[m_].notna()]
            if len(s) < 100: out.append(f"{en} n/a"); continue
            q80 = s.groupby(s.entry.dt.to_period('Q'))[m_].transform(lambda v: v.quantile(0.8)); top = s[m_] >= q80
            auc = roc_auc_score(s.WIN, s[m_]) if s[m_].nunique() > 1 else np.nan
            out.append(f"{en} AUC {auc:.3f} top20 {s[top].ret.mean()*100:+.2f}% vs rest {s[~top].ret.mean()*100:+.2f}%")
        print(f"   {lab:5s} " + ' | '.join(out))
# ---- grade part
tr = C[(yr <= 2021) & C.WK.notna()]; best = int(tr.groupby('WK').ret.mean().idxmax()); C['PWK'] = (C.WK == best).astype(float).where(C.WK.notna()); C['FG5'] = C.FG + C.PWK
print(f"\n  GRADE: best 2019-21 regime = {NM[best]}")
for lab, X in (('taken', C[C.TOOK]), ('cand', C)):
    xy = X.entry.dt.year
    for nm, col, hi, lo in (('FG  (3-4 minus 0-1)', 'FG', 3, 1), ('FG5 (4-5 minus 0-1)', 'FG5', 4, 1)):
        print(f"   {lab:5s} {nm}: " + ' | '.join(f"{en} {(X[(X[col] >= hi) & xy.between(a, b)].ret.mean() - X[(X[col] <= lo) & xy.between(a, b)].ret.mean())*100:+.2f}pp" for en, a, b in ERAS))
# ---- books
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(keys, asc, skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry'] + keys, ascending=[True] + asc, kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r_ in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r_ / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r_, n):
    c = mstats(r_); return f"  {nm:30s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r_, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(['RATIO', 'h1', 'tk'], [False, True, True]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio order)', base, nb))
for m_ in SC:
    C['_s'] = C[m_].fillna(C[m_].median())
    r_, n = book(['_s', 'RATIO', 'h1', 'tk'], [False, False, True, True]); ok, ne, p = verdict(r_, base, bd); print(fmt(f'{m_} first', r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
    lo = C[m_] < C.groupby(C.entry.dt.to_period('Q'))[m_].transform(lambda v: v.shift(1).expanding().quantile(0.2))
    r_, n = book(['RATIO', 'h1', 'tk'], [False, True, True], lo.fillna(False).values); ok, ne, p = verdict(r_, base, bd); print(fmt(f'{m_} skip bottom 20%', r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
r_, n = book(['RATIO', 'h1', 'tk'], [False, True, True], (C['LB-REGIME'] < 0).fillna(False).values); ok, ne, p = verdict(r_, base, bd); print(fmt('LB-REGIME skip if mean < 0', r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
r_, n = book(['RATIO', 'h1', 'tk'], [False, True, True], (C.WK == 2).values); ok, ne, p = verdict(r_, base, bd); print(fmt('(info) skip STRESSED', r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
