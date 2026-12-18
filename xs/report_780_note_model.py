"""780: a model on the note's inputs vs the grades for trade probability (declared in IDEOLOGY.md before results)."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import naive, yclose
from report_755_regime_switch import daily_reads
from vector_pine import run_state_machine
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
RAW = pd.read_pickle(SP + 'daily660.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R'].copy(); R9 = pd.read_pickle(SP + 'r759.pkl'); HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
B = pd.read_pickle('/home/claude/data772/r774_IEF.pkl')['S']; FG = json.load(open('/home/claude/wt_main/live_data/flipgrade_stats.json')); SPS = json.load(open('/home/claude/wt_main/sp500_sectors.json'))
spy = clean(RAW['SPY']); spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]
R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(spy[['open', 'high', 'low', 'close']].assign(datetime=spy.index))[0]) == 1, index=spy.index).astype(float).reindex(R.index)
vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
R['GROWTHOK'] = 1 - R.GROWTH; R['NOINFL'] = 1 - R.INFLRISK; R['GRADE'] = R[['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL']].sum(axis=1)
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
R['DISPLOW'] = daily_reads(RAW, sorted(C.tk.unique()))['DISP'].reindex(R.index)
R['HYIEF'] = R9.HYIEF.reindex(R.index); R['CRTIGHT'] = R9.CR_TREND.reindex(R.index)
z = clean(RAW['QQQ']); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]
def har_x(z):
    gk = (0.5 * np.log(z.high / z.low) ** 2 - (2 * np.log(2) - 1) * np.log(z.close / z.open) ** 2).clip(lower=1e-8)
    f = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    return f / np.sqrt(gk.rolling(22).mean())
def yang_zhang(z, n=22):
    o = np.log(z.open / z.close.shift(1)); c = np.log(z.close / z.open); rs = np.log(z.high / z.close) * np.log(z.high / z.open) + np.log(z.low / z.close) * np.log(z.low / z.open)
    k = 0.34 / (1.34 + (n + 1) / (n - 1)); return np.sqrt((o.rolling(n).var() + k * c.rolling(n).var() + (1 - k) * rs.rolling(n).mean()) * 252)
R['HARREL'] = (har_x(z) < 1).astype(float).reindex(R.index)
R['BONDW'] = (B.W == 1).astype(float).where(B.W.notna()).reindex(R.index)
R['APLUS'] = ((R.SPYBULL == 0) & (spy.close < spy.close.rolling(200).mean()).reindex(R.index).fillna(False)).astype(float)
DAY = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL', 'DISPLOW', 'HYIEF', 'BONDW', 'CRTIGHT', 'HARREL', 'APLUS', 'GRADE']
def prior(s, ts):
    ix = s.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
for c in DAY: C[c] = prior(R[c].dropna(), C.entry.values)
R7 = pd.read_pickle('/home/claude/data772/r777.pkl'); BB = R7['B']; sp = [t for t in BB.columns if t in SPS]; secs = pd.Series({t: SPS[t] for t in sp})
C['PEERS'] = np.nan; C['HARX'] = np.nan; C['YZ'] = np.nan
for tk, g in C.groupby('tk'):
    s = SPS.get(tk); pe = [t for t in secs[secs == s].index if t != tk]
    if pe: C.loc[g.index, 'PEERS'] = prior(BB[pe].mean(axis=1).where(BB[pe].notna().sum(axis=1) >= 5).dropna(), g.entry.values)
    if tk in RAW:
        q = clean(RAW[tk]); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
        C.loc[g.index, 'HARX'] = prior(har_x(q).dropna(), g.entry.values); C.loc[g.index, 'YZ'] = prior(yang_zhang(q).dropna(), g.entry.values)
C['H1'] = C.h1.astype(float); C['LRATIO'] = np.log(C.RATIO.clip(lower=1e-3))
FG_P = []
for f in FG['parts']:
    sd = FG['sides'][f]; C['P_' + f] = np.where(C[f].isna(), np.nan, ((C[f] > sd['median']) if sd['fav'] == 'high' else (C[f] <= sd['median'])).astype(float)); FG_P.append('P_' + f)
C['FG'] = C[FG_P].sum(axis=1, min_count=4); C['GB'] = np.select([C.GRADE <= 1, C.GRADE == 2, C.GRADE >= 3], [0, 1, 2], -1)
X_COLS = ['SPYBULL', 'VIXCALM', 'GROWTHOK', 'NOINFL', 'DISPLOW', 'HYIEF', 'BONDW', 'CRTIGHT', 'HARREL', 'APLUS', 'PEERS', 'ATRP15', 'RVOL15', 'HARX', 'YZ', 'H1', 'LRATIO']
C['WIN'] = (C.ret > 0).astype(int); C['yr'] = C.entry.dt.year
C = C.dropna(subset=X_COLS + ['FG']).reset_index(drop=True)
print(f"780: {len(C)} candidates with every input; win rate {C.WIN.mean():.1%}; by year " + ' '.join(f"{y}:{n}" for y, n in C.yr.value_counts().sort_index().items()))
def prep(tr, te):
    Xtr, Xte = tr[X_COLS].astype(float).copy(), te[X_COLS].astype(float).copy()
    for c in ('ATRP15', 'RVOL15', 'YZ'): Xtr[c], Xte[c] = np.log(Xtr[c].clip(lower=1e-6)), np.log(Xte[c].clip(lower=1e-6))
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1); return ((Xtr - mu) / sd).values, ((Xte - mu) / sd).values
def fit(kind, prm, tr):
    if kind == 'LOGIT': return LogisticRegression(C=prm, max_iter=2000)
    return HistGradientBoostingClassifier(max_depth=prm[0], max_iter=prm[1], learning_rate=0.05, min_samples_leaf=100, l2_regularization=1.0, random_state=0)
def predict(kind, prm, tr, te):
    if kind == 'GRADES':
        cell = tr.groupby(['GB', 'FG']).WIN.mean(); base = tr.WIN.mean()
        return np.array([cell.get((a, b), base) for a, b in zip(te.GB, te.FG)])
    Xtr, Xte = prep(tr, te); m = fit(kind, prm, tr).fit(Xtr, tr.WIN.values); return m.predict_proba(Xte)[:, 1]
def tune(kind, grid, D):
    best = None
    for prm in grid:
        aucs = []
        for y in sorted(D.yr.unique()):
            tr, te = D[D.yr != y], D[D.yr == y]; aucs.append(roc_auc_score(te.WIN, predict(kind, prm, tr, te)))
        a = float(np.mean(aucs)); print(f"    tune {kind} {prm}: LOYO AUC {a:.3f}")
        if best is None or a > best[1]: best = (prm, a)
    return best[0]
TR = C[C.yr <= 2021]
P_LOGIT = tune('LOGIT', [0.01, 0.1, 1.0], TR); P_GBM = tune('GBM', [(2, 100), (2, 300), (3, 100), (3, 300)], TR)
MODELS = [('GRADES', None), ('LOGIT', P_LOGIT), ('GBM', P_GBM)]
def report(tag, te, p, tr_rate):
    auc = roc_auc_score(te.WIN, p); bs = np.mean((p - te.WIN) ** 2); b0 = np.mean((tr_rate - te.WIN) ** 2); skill = 1 - bs / b0
    q = pd.qcut(pd.Series(p).rank(method='first'), 5, labels=False).values; top = q == 4
    cal = ' '.join(f"{p[q == k].mean():.0%}/{te.WIN.values[q == k].mean():.0%}" for k in range(5))
    return f"AUC {auc:.3f} Brier skill {skill:+.3f} | pred/actual win by quintile {cal} | top20% {te.ret.values[top].mean():+.2%} win {te.WIN.values[top].mean():.0%} vs rest {te.ret.values[~top].mean():+.2%}", auc, skill
print('\nFROZEN (fit 2019-21, judged on later eras)')
RES = {}
for nm, prm in MODELS:
    for en, a, b in (('19-21 in-sample', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)):
        te = C[C.yr.between(a, b)]; p = predict(nm, prm, TR, te); txt, auc, sk = report(en, te, p, TR.WIN.mean()); RES[(nm, en)] = (auc, sk)
        print(f"  {nm:6s} {en:15s} {txt}")
print('\nWALK-FORWARD (refit each year on all earlier years)')
for nm, prm in MODELS:
    out = []
    for y in range(2022, 2027):
        tr, te = C[C.yr < y], C[C.yr == y]
        if len(te) < 100: continue
        p = predict(nm, prm, tr, te); out.append((y, roc_auc_score(te.WIN, p), 1 - np.mean((p - te.WIN) ** 2) / np.mean((tr.WIN.mean() - te.WIN) ** 2)))
    print(f"  {nm:6s} " + ' | '.join(f"{y} AUC {a:.3f} skill {s:+.3f}" for y, a, s in out))
better = all(RES[(m, e)][0] > RES[('GRADES', e)][0] and RES[(m, e)][1] > RES[('GRADES', e)][1] for m in ('LOGIT',) for e in ('22-23', '24-26'))
better_g = all(RES[('GBM', e)][0] > RES[('GRADES', e)][0] and RES[('GBM', e)][1] > RES[('GRADES', e)][1] for e in ('22-23', '24-26'))
print(f"\nBETTER THAN THE GRADES in both test eras: LOGIT {'YES' if better else 'no'} | GBM {'YES' if better_g else 'no'}")
m = LogisticRegression(C=P_LOGIT, max_iter=2000).fit(prep(TR, TR)[0], TR.WIN.values); print('  LOGIT coefficients (2019-21, standardised): ' + ', '.join(f"{c} {w:+.3f}" for c, w in sorted(zip(X_COLS, m.coef_[0]), key=lambda z: -abs(z[1]))))
