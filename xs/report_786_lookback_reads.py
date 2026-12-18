"""786: lookback / online models on the 782-785 reads (SIGN-300, LOGIT-300/1000, ONLINE-EW, RUNNER-GBM-1000). Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
from vector_pine import run_state_machine
C = pd.read_pickle('/home/claude/data772/c785.pkl').sort_values('entry').reset_index(drop=True)
C['AH26'] = (C.C > C.AVH26).astype(float).where(C.AVH26.notna()); C['AH130'] = (C.C > C.AVH130).astype(float).where(C.AVH130.notna()); C['DL26'] = (C.C - C.AVL26) / C.ATR
READS = ['D20', 'D9', 'AB20', 'AB200', 'VH', 'VI', 'AH26', 'AH130', 'DL26']
RAW = pd.read_pickle(SP + 'daily660.pkl'); q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
sb = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float)
k = sb.index.searchsorted(C.entry.dt.normalize().values, side='left') - 1; C['SPYB'] = np.where(k >= 0, sb.values[np.clip(k, 0, None)], np.nan)
TAPE = ['SPYB', 'VIXZ']; C['WIN'] = (C.ret > 0).astype(int)
weeks = pd.date_range(C.entry.min().normalize() - pd.Timedelta(days=C.entry.min().weekday()), C.entry.max(), freq='W-MON')
ex_order = C.sort_values('exit').index.values; ex_t = C.exit.values[ex_order]
S = {m: pd.Series(np.nan, index=C.index) for m in ('SIGN300', 'LOGIT300', 'LOGIT1000', 'RUNGBM', 'ONLINE')}; SIDES = []
def zfit(W, cols):
    med = W[cols].median(); X = W[cols].fillna(med); mu, sd = X.mean(), X.std().replace(0, 1); return med, mu, sd
def zx(X, med, mu, sd, cols): return ((X[cols].fillna(med) - mu) / sd).values
for w in weeks:
    nxt = C.index[(C.entry >= w) & (C.entry < w + pd.Timedelta(days=7))]
    if not len(nxt): continue
    done = ex_order[ex_t < np.datetime64(w)]
    if len(done) < 300: continue
    X = C.loc[nxt]
    # SIGN-300
    W = C.loc[done[-300:]]; sc = np.zeros(len(nxt)); sides = {}
    for f in READS:
        v = W[f]; ok = v.notna()
        if ok.sum() < 50 or v[ok].nunique() < 2: continue
        s = np.sign(pd.Series(v[ok].values).corr(pd.Series(W.ret[ok].values), method='spearman')); sides[f] = s
        sv = np.sort(v[ok].values); pct = np.searchsorted(sv, X[f].fillna(np.nanmedian(sv)).values, side='right') / len(sv); sc += s * (pct - 0.5)
    S['SIGN300'][nxt] = sc; SIDES.append(dict(w=w, **sides))
    for nm, n_ in (('LOGIT300', 300), ('LOGIT1000', 1000)):
        if len(done) < n_: continue
        W = C.loc[done[-n_:]]; med, mu, sd = zfit(W, READS)
        if W.WIN.nunique() < 2: continue
        m = LogisticRegression(C=1.0, max_iter=500).fit(zx(W, med, mu, sd, READS), W.WIN.values); S[nm][nxt] = m.predict_proba(zx(X, med, mu, sd, READS))[:, 1]
    if len(done) >= 1000:
        W = C.loc[done[-1000:]]; cols = READS + TAPE; y = (W.ret >= W.ret.quantile(0.9)).astype(int)
        g = HistGradientBoostingClassifier(max_depth=2, max_iter=100, min_samples_leaf=30, random_state=7).fit(W[cols].values, y.values); S['RUNGBM'][nxt] = g.predict_proba(X[cols].values)[:, 1]
    # ONLINE-EW: weighted logit on every exited flip, weight 0.5 ** (age in flips / 300)
    Wd = C.loc[done[-3000:]]; age = np.arange(len(Wd))[::-1]; wt = 0.5 ** (age / 300); med, mu, sd = zfit(Wd.iloc[-1000:], READS)
    m = LogisticRegression(C=1.0, max_iter=500).fit(zx(Wd, med, mu, sd, READS), Wd.WIN.values, sample_weight=wt); S['ONLINE'][nxt] = m.predict_proba(zx(X, med, mu, sd, READS))[:, 1]
for m_, s_ in S.items(): C[m_] = s_
ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)); yr = C.entry.dt.year
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = pd.Series(False, index=C.index)
for j in order:
    e = C.at[j, 'entry']; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.at[j, 'exit']); took[j] = True
C['TOOK'] = took
print(f"786: {len(C)} candidates, scored from {C.SIGN300.first_valid_index() and C.entry[C.SIGN300.first_valid_index()]:%Y-%m-%d}")
for m_ in S:
    print(f"\n  {m_}")
    for lab, X in (('cand', C), ('taken', C[C.TOOK])):
        out = []
        for en, a, b in ERAS:
            s = X[X.entry.dt.year.between(a, b) & X[m_].notna()]
            if len(s) < 100: out.append(f"{en} n/a"); continue
            q80 = s.groupby(s.entry.dt.to_period('Q'))[m_].transform(lambda v: v.quantile(0.8)); top = s[m_] >= q80
            auc = roc_auc_score(s.WIN, s[m_]); run = (s.ret >= s.ret.quantile(0.9))
            out.append(f"{en} AUC {auc:.3f} top20 {s[top].ret.mean()*100:+.2f}% w{(s[top].ret > 0).mean():.0%} vs rest {s[~top].ret.mean()*100:+.2f}% w{(s[~top].ret > 0).mean():.0%}" + (f" runners {run[top].mean():.0%}" if m_ == 'RUNGBM' else ''))
        print(f"   {lab:5s} " + ' | '.join(out))
SD = pd.DataFrame(SIDES).set_index('w'); print('\n  SIGN-300 learned sides: share of weeks positive / number of side switches')
print('   ' + ', '.join(f"{f} {(SD[f] > 0).mean():.0%}/{int((SD[f].diff().abs() > 0).sum())}" for f in READS if f in SD))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(keys, asc, skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry'] + keys, ascending=[True] + asc, kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:28s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(['RATIO', 'h1', 'tk'], [False, True, True]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio order)', base, nb))
for m_ in S:
    C['_s'] = C[m_].fillna(C[m_].median())
    r, n = book(['_s', 'RATIO', 'h1', 'tk'], [False, False, True, True]); ok, ne, p = verdict(r, base, bd); print(fmt(f'{m_} first', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
    lo = C[m_] < C.groupby(C.entry.dt.to_period('Q'))[m_].transform(lambda v: v.shift(1).expanding().quantile(0.2))   # bottom 20% vs the scores seen before it in the quarter (no look-ahead)
    r, n = book(['RATIO', 'h1', 'tk'], [False, True, True], lo.fillna(False).values); ok, ne, p = verdict(r, base, bd); print(fmt(f'{m_} skip bottom 20%', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
C.drop(columns=['_s']).to_pickle('/home/claude/data772/c786.pkl')
