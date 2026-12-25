"""879: (A) does an upgraded vol model forecast vol better; (B) does it, or option levels, improve the big-flips model? (IDEOLOGY 879)"""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
F = pd.read_pickle('/home/claude/data867/vol879.pkl'); F['date'] = pd.to_datetime(F.date).astype('datetime64[ns]')
lg = lambda s: np.log(s.clip(lower=1e-10))
CUR = ['lATRP0', 'lRVd0', 'lRVw0', 'lRVm0']; UPG = ['lV1', 'lV5', 'lV22', 'lV66', 'DN22', 'TR1', 'TR2', 'lGJ5']
for c in ['ATRP0', 'RVd0', 'RVw0', 'RVm0', 'V1', 'V5', 'V22', 'V66', 'GJ5', 'FV5']: F['l' + c] = lg(F[c])
F = F.replace([np.inf, -np.inf], np.nan)
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); mu = np.nan_to_num(mu); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -6, 6), np.clip(np.nan_to_num((b - mu) / sd), -6, 6)
def ridge(a, y, b, lam=1.0): Az = np.c_[np.ones(len(a)), a]; return np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y)
print("(A) VOL MODEL: out-of-sample R^2 for ln(next-5-day variance), walk-forward monthly, pooled trailing 24 months")
VF = []
for grp, G in F.groupby('grp'):
    G = G.dropna(subset=['lFV5', 'lV22', 'lATRP0', 'lRVm0']).sort_values('date').reset_index(drop=True); mon = G.date.dt.to_period('M'); P = {k: np.full(len(G), np.nan) for k in ('current', 'upgraded')}
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((G.date < ms - pd.Timedelta('8D')) & (G.date >= ms - pd.DateOffset(months=24))).values; tb = (mon == mo).values
        if tr.sum() < 5000 or not tb.any(): continue
        for k, cols in (('current', CUR), ('upgraded', UPG)):
            a, b = zs(G.loc[tr, cols].values, G.loc[tb, cols].values); P[k][tb] = ridge(a, G.lFV5.values[tr], b)
    m = np.isfinite(P['current']) & np.isfinite(P['upgraded']); y = G.lFV5.values[m]
    r2 = {k: 1 - np.sum((y - P[k][m]) ** 2) / np.sum((y - y.mean()) ** 2) for k in P}
    yrs = G.date.dt.year.values[m]; by = {yy: (1 - np.sum((y[yrs == yy] - P['upgraded'][m][yrs == yy]) ** 2) / np.sum((y[yrs == yy] - y[yrs == yy].mean()) ** 2)) - (1 - np.sum((y[yrs == yy] - P['current'][m][yrs == yy]) ** 2) / np.sum((y[yrs == yy] - y[yrs == yy].mean()) ** 2)) for yy in sorted(set(yrs))}
    print(f"  {grp}: {m.sum():,} name-days | R^2 current {r2['current']:.3f} -> upgraded {r2['upgraded']:.3f} | upgraded better in {sum(v > 0 for v in by.values())}/{len(by)} years ({' '.join(f'{k} {v:+.3f}' for k, v in by.items())})")
    VF.append(G.assign(VOLF=P['upgraded'])[['tk', 'date', 'VOLF'] + UPG + ['V22']])
VF = pd.concat(VF).sort_values('date')
# option levels (lc chain names)
K = pd.read_pickle('/home/claude/data867/skew872.pkl'); K = K[K.ATM.between(.03, 3)]; D = pd.read_pickle('/home/claude/data867/greekflow877.pkl').sort_values(['tk', 'day'])
OP = K[['tk', 'day', 'ATM', 'IVC25', 'IVP25']].merge(D[['tk', 'day', 'PCV', 'VNAF', 'VNAOI', 'vv']], on=['tk', 'day'], how='outer').sort_values(['tk', 'day'])
OP['PSKEW'] = OP.IVP25 - OP.ATM; OP['CSKEW'] = OP.IVC25 - OP.ATM; OP['lPCV'] = np.log(OP.PCV.clip(.02, 50)); OP['VEGR'] = np.log(OP.vv / OP.groupby('tk').vv.transform(lambda s: s.rolling(252, min_periods=60).median()))
ch = []
import glob
for f in glob.glob('/home/claude/wt_main/live_data/opt_feat_seed/*.csv'):
    x = pd.read_csv(f, parse_dates=['date']).sort_values('date'); x['CHARM'] = x.charm.rolling(252, min_periods=120).rank(pct=True); ch.append(x[['date', 'CHARM']].assign(tk=f.split('/')[-1][:-4]).rename(columns={'date': 'day'}))
OP = OP.merge(pd.concat(ch), on=['tk', 'day'], how='left'); OP['day'] = pd.to_datetime(OP.day).astype('datetime64[ns]'); OP = OP.sort_values('day')
OPTL = ['PSKEW', 'CSKEW', 'VRP', 'lPCV', 'VNAF', 'VNAOI', 'VEGR', 'CHARM']
def X_of(L, drop=()):
    cols = [c for c in EM.FEAT if c not in drop]; X = L[cols].astype(float).copy()
    for f in EM.LOGF:
        if f in X: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan).values
def wf(Z, X, y, kind, lam=1.0):
    P = np.full(len(Z), np.nan); mon = Z.t.dt.to_period('M'); fy = np.isfinite(y)
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((Z.exit < ms) & (Z.t >= ms - pd.DateOffset(months=12))).values & fy; tb = (mon == mo).values
        if tr.sum() < 150 or not tb.any(): continue
        a, b = zs(X[tr], X[tb])
        if kind == 'ridge': P[tb] = ridge(a, y[tr], b, lam)
        elif y[tr].min() != y[tr].max(): P[tb] = LogisticRegression(C=.3, max_iter=500).fit(a, y[tr]).predict_proba(b)[:, 1]
    return P
def cap(g, p): big = g.run >= g.run.quantile(.9); top = p >= np.quantile(p, .8); return (big & top).sum() / max(big.sum(), 1)
VOLC = ['ATRP', 'RVd', 'RVw', 'RVm']
print("\n(B) BIG-FLIPS MODEL: run rho | big-move capture | eras where rho AND capture both beat base | JUMP AUC in the top fifth (by era)")
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')); Z['t'] = pd.to_datetime(Z.t); Z['exit'] = pd.to_datetime(Z.exit); Z['row'] = np.arange(len(Z))
    Z['d0'] = Z.t.dt.normalize().astype('datetime64[ns]'); M = pd.merge_asof(Z.sort_values('d0'), VF, left_on='d0', right_on='date', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('7D')).sort_values('row')
    for c in ['VOLF'] + UPG + ['V22']: Z[c] = M[c].values
    if book == 'lc':
        M2 = pd.merge_asof(Z.sort_values('d0'), OP[['tk', 'day'] + ['PSKEW', 'CSKEW', 'ATM', 'lPCV', 'VNAF', 'VNAOI', 'VEGR', 'CHARM']], left_on='d0', right_on='day', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('7D')).sort_values('row')
        for c in ['PSKEW', 'CSKEW', 'ATM', 'lPCV', 'VNAF', 'VNAOI', 'VEGR', 'CHARM']: Z[c] = M2[c].values
        Z['VRP'] = Z.ATM / np.sqrt(252 * Z.V22)
    panels = [('full universe' if book == 'lc' else 'all flips', Z.reset_index(drop=True))]
    if book == 'lc':
        W = pd.read_parquet('/mnt/user-data/uploads/fartpie/xs/ext/wide_T.parquet', columns=['tk', 'entry', 'ratio', 'sp']); W['wd'] = pd.to_datetime(W.entry).dt.tz_localize(None).dt.normalize().astype('datetime64[ns]') if pd.to_datetime(W.entry).dt.tz is not None else pd.to_datetime(W.entry).dt.normalize().astype('datetime64[ns]')
        W = W.groupby(['tk', 'wd']).agg(ratio=('ratio', 'last'), sp=('sp', 'last')).reset_index().sort_values('wd')
        Mw = pd.merge_asof(Z.sort_values('d0'), W, left_on='d0', right_on='wd', by='tk', tolerance=pd.Timedelta('3D')).sort_values('row'); Z['GATE'] = ((Mw.ratio >= 1.5) & Mw.sp.astype(bool)).values
        print(f"\n  {book} {tf}: {len(Z):,} flips, {Z.GATE.mean():.0%} in the options-ratio universe")
        panels += [('options-ratio universe', Z[Z.GATE].reset_index(drop=True)), ('38 chain names', Z[Z.PSKEW.notna()].reset_index(drop=True)),
                   ('chain names in the ratio universe', Z[Z.PSKEW.notna() & Z.GATE].reset_index(drop=True))]
    for pname, Y in panels:
        y = np.log1p(Y.run.values); Xb = X_of(Y)
        V = {'base': Xb, 'B1 + VOLF': np.c_[Xb, Y[['VOLF']].values], 'B2 upgraded vol inputs': np.c_[X_of(Y, VOLC), Y[UPG].values]}
        if pname in ('38 chain names', 'chain names in the ratio universe'): V['B3 + option levels'] = np.c_[Xb, Y[OPTL].values]; V['B4 upgraded vol + options'] = np.c_[X_of(Y, VOLC), Y[UPG + OPTL].values]
        P = {k: wf(Y, X.astype(float), y, 'ridge') for k, X in V.items()}; m = np.all([np.isfinite(p) for p in P.values()], 0); S = Y[m].reset_index(drop=True)
        print(f"\n  {book} {tf} - {pname}: {m.sum():,} flips scored")
        base_e = {e: (spearmanr(P['base'][m][S.era == e], g.run)[0], cap(g, P['base'][m][S.era == e])) for e, g in S.groupby('era') if len(g) >= 100}
        fc = P['base'][m]; mon = S.t.dt.to_period('M'); cuts = {mo: np.nanquantile(fc[((S.t < mo.to_timestamp()) & (S.t >= mo.to_timestamp() - pd.DateOffset(months=12))).values], .8) if ((S.t < mo.to_timestamp()) & (S.t >= mo.to_timestamp() - pd.DateOffset(months=12))).sum() > 50 else np.nan for mo in mon.unique()}
        topm = fc >= mon.map(cuts).values.astype(float); T = S[topm].reset_index(drop=True); T['fc'] = fc[topm]; T['JUMP'] = (T.run >= .5 * np.expm1(T.fc)).astype(int)
        for k, p in P.items():
            pm = p[m]; e_ok = 0; ne = 0
            for e, g in S.groupby('era'):
                if e not in base_e: continue
                ne += 1; r_, c_ = spearmanr(pm[S.era == e], g.run)[0], cap(g, pm[S.era == e]); e_ok += (r_ > base_e[e][0]) and (c_ > base_e[e][1])
            Xj = np.c_[np.nan_to_num(X_of(T)), T.fc.values] if k == 'base' else np.c_[np.nan_to_num(V[k][m][topm].astype(float)), T.fc.values]
            pj = wf(T, Xj, T.JUMP.values.astype(float), 'logit'); mj = np.isfinite(pj)
            auc = roc_auc_score(T.JUMP[mj], pj[mj]) if mj.sum() > 100 else np.nan
            ae = ' '.join(f"{e} {roc_auc_score(g.JUMP, pj[mj][T[mj].era.values == e]):.3f}" for e, g in T[mj].groupby('era') if g.JUMP.nunique() == 2 and len(g) >= 60)
            caps = np.mean([cap(g, pm[S.era == e]) for e, g in S.groupby('era') if e in base_e])
            print(f"     {k:26s} rho {spearmanr(pm, S.run)[0]:+.3f} | capture {caps:.0%} | both up {e_ok}/{ne} eras | JUMP AUC {auc:.3f} ({ae})")
        if pname in ('38 chain names', 'chain names in the ratio universe'):
            print("     declared hypotheses inside the top fifth - JUMP by quintile (low .. high) | high > low in how many non-bear years")
            T['yr'] = T.t.dt.year
            for c in ['CSKEW', 'PSKEW', 'VRP', 'CHARM', 'lPCV', 'VEGR']:
                X_ = T[T[c].notna()]
                if len(X_) < 200: continue
                q = pd.qcut(X_[c].rank(method='first'), 5, labels=False); jr = X_.groupby(q).JUMP.mean(); yrs = [y_ for y_ in sorted(X_.yr.unique()) if y_ not in (2018, 2022)]
                w = sum(X_[(q == 4) & (X_.yr == y_)].JUMP.mean() > X_[(q == 0) & (X_.yr == y_)].JUMP.mean() for y_ in yrs)
                print(f"       {c:6s} {' '.join(f'{v:.0%}' for v in jr.values)} | {w}/{len(yrs)} (n {len(X_):,})")
