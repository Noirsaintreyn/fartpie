"""781: the note's inputs on rolling lookbacks (declared in IDEOLOGY.md before results). Data build copied from 780."""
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

if not __import__('os').path.exists('/home/claude/data772/c781.pkl'): C.to_pickle('/home/claude/data772/c781.pkl')
# ================= the lookback test (781)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
C = pd.read_pickle('/home/claude/data772/c781.pkl').sort_values('entry').reset_index(drop=True)
LOGC = ['ATRP15', 'RVOL15', 'YZ']
def mat(D):
    X = D[X_COLS].astype(float).copy()
    for c in LOGC: X[c] = np.log(X[c].clip(lower=1e-6))
    return X
XA = mat(C); WEEK = C.entry.dt.to_period('W-SUN').dt.start_time
LBS = [('N300', 300, None), ('N1000', 1000, None), ('N2000', 2000, None), ('6M', None, 182), ('12M', None, 365)]
P = {f'{m}|{lb}': np.full(len(C), np.nan) for lb, _, _ in LBS for m in ('GRADES', 'LOGIT', 'GBM')}; BASE = {lb: np.full(len(C), np.nan) for lb, _, _ in LBS}
ex = C.exit.values
for wk in sorted(WEEK.unique()):
    idx = np.where(WEEK.values == wk)[0]; done = np.where(ex < np.datetime64(wk))[0]
    if len(done) < 300: continue
    done = done[np.argsort(ex[done])]
    for lb, n, days in LBS:
        tr = done[-n:] if n else done[ex[done] >= np.datetime64(wk - pd.Timedelta(days=days))]
        if len(tr) < 200 or C.WIN.values[tr].min() == C.WIN.values[tr].max(): continue
        y = C.WIN.values[tr]; base = y.mean(); BASE[lb][idx] = base
        g = C.iloc[tr].groupby(['GB', 'FG']).WIN.agg(['sum', 'count']); cell = (g['sum'] + 20 * base) / (g['count'] + 20)
        P[f'GRADES|{lb}'][idx] = [cell.get((a, b), base) for a, b in zip(C.GB.values[idx], C.FG.values[idx])]
        Xtr = XA.values[tr]; mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0); sd[sd == 0] = 1; Z = (Xtr - mu) / sd; Zt = (XA.values[idx] - mu) / sd
        P[f'LOGIT|{lb}'][idx] = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y).predict_proba(Zt)[:, 1]
        P[f'GBM|{lb}'][idx] = HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05, min_samples_leaf=30, l2_regularization=1.0, random_state=0).fit(Z, y).predict_proba(Zt)[:, 1]
ERAS = (('20-21', 2020, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)); RES = {}
print('\n781 LOOKBACK MODELS (refit weekly on flips already exited; every era out of sample)')
for lb, _, _ in LBS:
    print(f"\n  lookback {lb}")
    for m in ('GRADES', 'LOGIT', 'GBM'):
        p = P[f'{m}|{lb}']; cells = []
        for en, a, b in ERAS:
            k = (C.yr.between(a, b) & ~np.isnan(p) & ~np.isnan(BASE[lb])).values; pp, yy, rr = p[k], C.WIN.values[k], C.ret.values[k]
            auc = roc_auc_score(yy, pp); sk = 1 - np.mean((pp - yy) ** 2) / np.mean((BASE[lb][k] - yy) ** 2)
            top = pp >= np.quantile(pp, .8); RES[(lb, m, en)] = (auc, sk)
            cells.append(f"{en} AUC {auc:.3f} skill {sk:+.3f} top20 {rr[top].mean():+.2%} w{yy[top].mean():.0%} vs {rr[~top].mean():+.2%}")
        print(f"    {m:6s} " + ' | '.join(cells))
    k = (C.yr >= 2024).values & ~np.isnan(P[f'LOGIT|{lb}'])
    q = pd.qcut(pd.Series(P[f'LOGIT|{lb}'][k]).rank(method='first'), 5, labels=False).values
    print('    LOGIT calibration 24-26 (pred/actual win by quintile): ' + ' '.join(f"{P[f'LOGIT|{lb}'][k][q == j].mean():.0%}/{C.WIN.values[k][q == j].mean():.0%}" for j in range(5)))
print('\nBETTER TRADE PROBABILITY (AUC and skill above GRADES-LB in 22-23 and 24-26, skill > 0 in 24-26):')
for lb, _, _ in LBS:
    for m in ('LOGIT', 'GBM'):
        ok = all(RES[(lb, m, e)][0] > RES[(lb, 'GRADES', e)][0] and RES[(lb, m, e)][1] > RES[(lb, 'GRADES', e)][1] for e in ('22-23', '24-26')) and RES[(lb, m, '24-26')][1] > 0
        print(f"  {lb:6s} {m:6s} {'YES' if ok else 'no'}")
pd.to_pickle(dict(P=P, BASE=BASE), '/home/claude/data772/p781.pkl')
