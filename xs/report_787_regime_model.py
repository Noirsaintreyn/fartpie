"""787: all inputs + HMM / Hurst regime reader + state-machine lookback. Declared in IDEOLOGY.md before results."""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
src = open('xs/report_776_weighted_score.py').read(); exec(src[:src.index("order = S.sort_values")])   # macro reads for every candidate (S), prior close
MAC = READS + ['GRADE']; S['GRADE'] = S[['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL']].sum(axis=1, min_count=4)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from hmmlearn.hmm import GaussianHMM
from report_707_learner_largecap import UP, bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/c786.pkl').drop(columns=['SIGN300', 'LOGIT300', 'LOGIT1000', 'RUNGBM', 'ONLINE'])
C = C.merge(S[['tk', 'entry', 'h1'] + MAC].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left').sort_values('entry').reset_index(drop=True)
print(f"787: {len(C)} candidates; macro reads present {C.GRADE.notna().mean():.0%}")
def dfa(x, scales=(4, 8, 16, 32, 64)):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 4 * max(scales): scales = tuple(s for s in scales if 4 * s <= len(x))
    if len(scales) < 3: return np.nan
    y = np.cumsum(x - x.mean()); F = []
    for s in scales:
        n = len(y) // s; seg = y[:n * s].reshape(n, s); t = np.arange(s)
        res = [np.sqrt(np.mean((g - np.polyval(np.polyfit(t, g, 1), t)) ** 2)) for g in seg]; F.append(np.mean(res))
    return np.polyfit(np.log(scales), np.log(F), 1)[0]
# ---- HMM on SPY daily, monthly refit on the trailing 750 days, filtered probability = posterior at the last day of the sequence up to t
r = np.log(q.close).diff(); feat = pd.DataFrame({'r': r, 'v': np.log(r.rolling(5).std()), 'm': np.log(q.close).diff(20)}).dropna()
days = feat.index; P = pd.DataFrame(np.nan, index=days, columns=['P0', 'P1', 'P2'])
for m0 in pd.date_range('2018-12-31', days.max(), freq='ME'):
    tr = feat[feat.index <= m0].iloc[-750:]
    if len(tr) < 500: continue
    mu, sd = tr.mean(), tr.std(); Z = ((tr - mu) / sd).values
    hm = GaussianHMM(n_components=3, covariance_type='full', n_iter=200, random_state=7).fit(Z)
    ordv = np.argsort(hm.means_[:, 1])                                       # calm / mid / stress by mean vol
    nxt = feat[(feat.index > m0) & (feat.index <= m0 + pd.offsets.MonthEnd(1))].index
    for d in nxt:
        seq = ((feat[feat.index <= d].iloc[-750:] - mu) / sd).values; P.loc[d] = hm.predict_proba(seq)[-1][ordv]
sh = r.rolling(120).apply(dfa, raw=True)
def prior(s, ts):
    s = s.dropna(); k = s.index.searchsorted(pd.DatetimeIndex(ts).normalize(), side='left') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
for c in ('P0', 'P1', 'P2'): C[c] = prior(P[c], C.entry.values)
C['HSTATE'] = np.nanargmax(C[['P0', 'P1', 'P2']].fillna(-1).values, axis=1).astype(float); C.loc[C.P0.isna(), 'HSTATE'] = np.nan
C['HSPY'] = prior(sh, C.entry.values)
C['HSTK'] = np.nan
for f in sorted(glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]; g = C[C.tk == tk]
    if not len(g): continue
    H = bars15(f); lr = np.log(H.close).diff().values
    C.loc[g.index, 'HSTK'] = [dfa(lr[max(1, k - 259):k + 1]) if k >= 270 else np.nan for k in (H.index.searchsorted(e) - 1 for e in g.entry)]
print(f"  HMM state share (calm/mid/stress): {(C.HSTATE == 0).mean():.0%}/{(C.HSTATE == 1).mean():.0%}/{(C.HSTATE == 2).mean():.0%}; stock Hurst median {C.HSTK.median():.3f}, SPY Hurst median {C.HSPY.median():.3f}")
yr = C.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = pd.Series(False, index=C.index)
for j in order:
    e = C.at[j, 'entry']; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.at[j, 'exit']); took[j] = True
C['TOOK'] = took
def st(x): return f"{x.ret.mean()*100:+.2f}% w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
print('\n  MECHANISM CHECK - stock 15m Hurst > 0.5 (persistent) vs < 0.5:')
for lab, X in (('cand', C), ('taken', C[C.TOOK])):
    xy = X.entry.dt.year; print(f"   {lab:5s} " + ' | '.join(f"{en} >0.5 {st(X[(X.HSTK > .5) & xy.between(a, b)])} vs <0.5 {st(X[(X.HSTK <= .5) & xy.between(a, b)])}" for en, a, b in ERAS))
print('  SPY daily Hurst > 0.5 vs < 0.5 (candidates): ' + ' | '.join(f"{en} {st(C[(C.HSPY > .5) & yr.between(a, b)])} vs {st(C[(C.HSPY <= .5) & yr.between(a, b)])}" for en, a, b in ERAS))
print('  HMM state (candidates / taken): ' + ' | '.join(f"{en} " + ', '.join(f"{['calm', 'mid', 'stress'][s]} {C[(C.HSTATE == s) & yr.between(a, b)].ret.mean()*100:+.2f}/{C[(C.HSTATE == s) & yr.between(a, b) & C.TOOK].ret.mean()*100:+.2f} (n{int(((C.HSTATE == s) & yr.between(a, b)).sum())})" for s in range(3)) for en, a, b in ERAS))
FLIP = ['ATRP15', 'RVOL15', 'HARX', 'YZ', 'FG', 'RATIO', 'h1', 'D9', 'D20', 'AB20', 'AB200', 'VH', 'AH26', 'AH130', 'DL26']
REG = ['P0', 'P1', 'P2', 'HSPY', 'HSTK']; X_ = MAC + FLIP + REG; C['h1'] = C.h1.astype(float); C['WIN'] = (C.ret > 0).astype(int)
ex_order = C.sort_values('exit').index.values; ex_t = C.exit.values[ex_order]
weeks = pd.date_range(C.entry.min().normalize() - pd.Timedelta(days=C.entry.min().weekday()), C.entry.max(), freq='W-MON')
SC = {m: pd.Series(np.nan, index=C.index) for m in ('STATE300', 'ALL300', 'GBM1000')}
def fitlog(W, X):
    med = W[X_].median(); A = W[X_].fillna(med); mu, sd = A.mean(), A.std().replace(0, 1)
    if W.WIN.nunique() < 2: return None
    m = LogisticRegression(C=1.0, max_iter=1000).fit(((A - mu) / sd).values, W.WIN.values); return m.predict_proba(((X[X_].fillna(med) - mu) / sd).values)[:, 1]
for w in weeks:
    nxt = C.index[(C.entry >= w) & (C.entry < w + pd.Timedelta(days=7))]; done = ex_order[ex_t < np.datetime64(w)]
    if not len(nxt) or len(done) < 300: continue
    X = C.loc[nxt]; W = C.loc[done[-300:]]; p = fitlog(W, X)
    if p is not None: SC['ALL300'][nxt] = p
    D = C.loc[done]
    for s in range(3):
        ix = X.index[X.HSTATE == s]
        if not len(ix): continue
        Ws = D[D.HSTATE == s].iloc[-300:]
        if len(Ws) < 100: SC['STATE300'][ix] = SC['ALL300'][ix]; continue
        p = fitlog(Ws, C.loc[ix])
        if p is not None: SC['STATE300'][ix] = p
    ix = X.index[X.HSTATE.isna()]; SC['STATE300'][ix] = SC['ALL300'][ix]
    if len(done) >= 1000:
        W = C.loc[done[-1000:]]; y = (W.ret >= W.ret.quantile(0.9)).astype(int)
        g = HistGradientBoostingClassifier(max_depth=2, max_iter=100, min_samples_leaf=30, random_state=7).fit(W[X_].values, y.values); SC['GBM1000'][nxt] = g.predict_proba(X[X_].values)[:, 1]
for m_, s_ in SC.items(): C[m_] = s_
for m_ in SC:
    print(f"\n  {m_}")
    for lab, X in (('cand', C), ('taken', C[C.TOOK])):
        out = []
        for en, a, b in ERAS:
            s = X[X.entry.dt.year.between(a, b) & X[m_].notna()]
            if len(s) < 100: out.append(f"{en} n/a"); continue
            q80 = s.groupby(s.entry.dt.to_period('Q'))[m_].transform(lambda v: v.quantile(0.8)); top = s[m_] >= q80; run = s.ret >= s.ret.quantile(0.9)
            out.append(f"{en} AUC {roc_auc_score(s.WIN, s[m_]):.3f} top20 {s[top].ret.mean()*100:+.2f}% w{(s[top].ret > 0).mean():.0%} vs rest {s[~top].ret.mean()*100:+.2f}% w{(s[~top].ret > 0).mean():.0%} runners {run[top].mean():.0%}")
        print(f"   {lab:5s} " + ' | '.join(out))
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
    c = mstats(r_); return f"  {nm:26s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r_, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(['RATIO', 'h1', 'tk'], [False, True, True]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio order)', base, nb))
for m_ in SC:
    C['_s'] = C[m_].fillna(C[m_].median())
    r_, n = book(['_s', 'RATIO', 'h1', 'tk'], [False, False, True, True]); ok, ne, p = verdict(r_, base, bd); print(fmt(f'{m_} first', r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
    lo = C[m_] < C.groupby(C.entry.dt.to_period('Q'))[m_].transform(lambda v: v.shift(1).expanding().quantile(0.2))
    r_, n = book(['RATIO', 'h1', 'tk'], [False, True, True], lo.fillna(False).values); ok, ne, p = verdict(r_, base, bd); print(fmt(f'{m_} skip bottom 20%', r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
C.drop(columns=['_s']).to_pickle('/home/claude/data772/c787.pkl')
