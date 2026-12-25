"""878: do option inputs improve the big-moves model / the vol model (longs), and do they unlock shorts? (IDEOLOGY 878)"""
import sys, pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
O = pd.read_pickle('/home/claude/data867/opt878.pkl'); OPT = ['RAT', 'PCV', 'SKW5', 'RR5', 'VCS', 'VNAF', 'dVNAOI5', 'VEG']
VOL = ['HAWK', 'HAWK_UP', 'JSH', 'SQZ', 'USV', 'VAHEAD', 'ONS', 'VOV', 'IV', 'IVRV', 'IVCH5', 'IVZ']
def X_of(L):
    X = L[EM.FEAT].astype(float).copy()
    for f in EM.LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan).values
def addopt(Z):
    Z = Z.copy(); Z['row'] = np.arange(len(Z)); Z['d0'] = pd.to_datetime(Z.t).dt.normalize().astype('datetime64[ns]')
    M = pd.merge_asof(Z.sort_values('d0'), O, left_on='d0', right_on='od', by='tk', allow_exact_matches=False, tolerance=pd.Timedelta('5D')).sort_values('row')
    for c in OPT: Z[c] = M[c].values
    return Z
def prep(X): X = X.astype(float); return np.where(np.isfinite(X), X, np.nan)
def zs(a, b):
    mu, sd = np.nanmean(a, 0), np.nanstd(a, 0); mu = np.nan_to_num(mu); sd[~(sd > 0)] = 1; return np.clip(np.nan_to_num((a - mu) / sd), -5, 5), np.clip(np.nan_to_num((b - mu) / sd), -5, 5)
def wf(Z, X, y, kind, lam=3):
    P = np.full(len(Z), np.nan); mon = pd.to_datetime(Z.t).dt.to_period('M'); ex = pd.to_datetime(Z.exit); t = pd.to_datetime(Z.t); fy = np.isfinite(y)
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tr = ((ex < ms) & (t >= ms - pd.DateOffset(months=12))).values & fy; tb = (mon == mo).values
        if tr.sum() < 150 or not tb.any(): continue
        a, b = zs(X[tr], X[tb])
        if kind == 'ridge': Az = np.c_[np.ones(len(a)), a]; P[tb] = np.c_[np.ones(len(b)), b] @ np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y[tr])
        elif y[tr].min() != y[tr].max(): P[tb] = LogisticRegression(C=.3, max_iter=500).fit(a, y[tr]).predict_proba(b)[:, 1]
    return P
def capture(Z, P):
    S = Z.assign(P=P).dropna(subset=['P']); out = []
    for e, g in S.groupby('era'):
        big = g.run >= g.run.quantile(.9); top = g.P >= g.P.quantile(.8); out.append((big & top).sum() / max(big.sum(), 1))
    return np.mean(out), S.groupby('era').apply(lambda g: ((g.run >= g.run.quantile(.9)) & (g.P >= g.P.quantile(.8))).sum() / max((g.run >= g.run.quantile(.9)).sum(), 1))
ERA = lambda t: np.select([t.dt.year <= 2021, t.dt.year <= 2023], ['19-21', '22-23'], '24-26')
for side in ('LONGS', 'SHORTS'):
    for tf in ('15m', '1h'):
        if side == 'LONGS':
            Z = pickle.load(open(f'/home/claude/data833/r857_lc_{tf}.pkl', 'rb')); V = pd.read_pickle('/home/claude/data833/r870_vol.pkl'); V = V[V.book.eq('lc') & V.tf.eq(tf)].drop(columns=['book', 'tf'])
        else:
            A = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb'))['A']; Z = A[(A.book == 'lc') & (A.tf == tf) & (A.side == -1)].copy(); Z['net'] = Z.pnl - .0002
            V = pd.read_pickle('/home/claude/data833/r878_volbear.pkl'); V = V[V.tf.eq(tf)].drop(columns=['book', 'tf'])
        Z['t'] = pd.to_datetime(Z.t); V['t'] = pd.to_datetime(V.t); Z = Z.merge(V, on=['tk', 't'], how='left'); Z = addopt(Z).reset_index(drop=True); Z['era'] = ERA(Z.t)
        Z = Z[Z.VCS.notna()].reset_index(drop=True)                                                   # flips with the chain inputs (38 names)
        Xb = prep(X_of(Z)); y = np.log1p(Z.run.values)
        sets = {'base': Xb, '+ options': np.c_[Xb, prep(Z[OPT].values)], '+ vol': np.c_[Xb, prep(Z[VOL].values)], '+ vol + options': np.c_[Xb, prep(Z[VOL + OPT].values)]}
        print(f"\n{'=' * 16} {side} lc {tf}: {len(Z):,} flips on the 38 chain names")
        P = {k: wf(Z, X, y, 'ridge') for k, X in sets.items()}; m = np.all([np.isfinite(p) for p in P.values()], 0)
        print("  (c) run model (big moves): rho with the run | share of each era's biggest 10% of runs caught by the model's top fifth (19-21 / 22-23 / 24-26)")
        for k, p in P.items():
            cap, ce = capture(Z[m], p[m]); print(f"     {k:16s} rho {spearmanr(p[m], Z.run[m])[0]:+.3f} | big-move capture {cap:.0%} ({' / '.join(f'{v:.0%}' for v in ce.values)})")
        # top fifth by the BASE forecast (trailing-12m cut) -> JUMP
        fc = P['base']; S = Z.assign(fc=fc).dropna(subset=['fc']).copy(); S['cut'] = [S.fc[(S.t < x) & (S.t >= x - pd.DateOffset(months=12))].quantile(.8) for x in S.t.dt.to_period('M').dt.to_timestamp()] if len(S) < 20000 else np.nan
        if S.cut.isna().all():
            mon = S.t.dt.to_period('M'); cuts = {mo: S.fc[(S.t < mo.to_timestamp()) & (S.t >= mo.to_timestamp() - pd.DateOffset(months=12))].quantile(.8) for mo in mon.unique()}; S['cut'] = mon.map(cuts).values
        T = S[S.fc >= S.cut].reset_index(drop=True); T['JUMP'] = (T.run >= .5 * np.expm1(T.fc)).astype(int)
        print(f"  top fifth (base model, trailing cut): {len(T):,} flips, JUMP {T.JUMP.mean():.0%}")
        print("  (a) JUMP rate by option-input quintile inside the top fifth (low .. high) | high > low in how many years (excl. 2018, 2022)")
        T['yr'] = T.t.dt.year
        for c in OPT:
            Sx = T[T[c].notna()]
            if len(Sx) < 200: continue
            q = pd.qcut(Sx[c].rank(method='first'), 5, labels=False); jr = Sx.groupby(q).JUMP.mean(); yrs = [y_ for y_ in sorted(Sx.yr.unique()) if y_ not in (2018, 2022)]
            w = sum(Sx[(q == 4) & (Sx.yr == y_)].JUMP.mean() > Sx[(q == 0) & (Sx.yr == y_)].JUMP.mean() for y_ in yrs)
            print(f"     {c:8s} {' '.join(f'{v:.0%}' for v in jr.values)} | {w}/{len(yrs)} (n {len(Sx):,})")
        Xt = {'base': np.c_[prep(X_of(T)), T.fc.values], '+ vol': np.c_[prep(X_of(T)), T.fc.values, prep(T[VOL].values)], '+ options': np.c_[prep(X_of(T)), T.fc.values, prep(T[OPT].values)],
              '+ vol + options': np.c_[prep(X_of(T)), T.fc.values, prep(T[VOL + OPT].values)]}
        PJ = {k: wf(T, X, T.JUMP.values.astype(float), 'logit') for k, X in Xt.items()}; mj = np.all([np.isfinite(p) for p in PJ.values()], 0)
        print("  (b) P(JUMP) in the top fifth, walk-forward 12m: AUC | by era")
        for k, p in PJ.items():
            Sx = T[mj].assign(p=p[mj]); print(f"     {k:16s} AUC {roc_auc_score(Sx.JUMP, Sx.p):.3f} | " + ' '.join(f"{e} {roc_auc_score(g.JUMP, g.p):.3f}" for e, g in Sx.groupby('era') if g.JUMP.nunique() == 2))
        if side == 'SHORTS':
            print("  UNLOCK check: each model's top fifth (trailing-12m 80th pct of its own forecast), short to the vector exit after 2 bp | train 2019-21 | test 2018+2022+ | eras")
            for k, p in P.items():
                S2 = Z.assign(fc=p).dropna(subset=['fc']).copy(); mon = S2.t.dt.to_period('M')
                cuts = {mo: S2.fc[(S2.t < mo.to_timestamp()) & (S2.t >= mo.to_timestamp() - pd.DateOffset(months=12))].quantile(.8) for mo in mon.unique()}; S2['cut'] = mon.map(cuts).values
                Tp = S2[S2.fc >= S2.cut]; tr = Tp[Tp.t.dt.year.between(2019, 2021)]; te = Tp[~Tp.t.dt.year.between(2019, 2021)]; er = Tp.groupby('era').net.mean()
                ok = tr.net.mean() > 0 and te.net.mean() > 0 and (er > 0).sum() >= 2
                print(f"     {k:16s} n {len(Tp):5,} mean {Tp.net.mean():+.2%} (all bear flips {S2.net.mean():+.2%}) | train {tr.net.mean():+.2%} | test {te.net.mean():+.2%} | " + ' '.join(f"{e} {v:+.2%}" for e, v in er.items()) + f" -> {'UNLOCK' if ok else 'no'}")
            print("  option inputs on ALL bear flips (short P&L by quintile, low .. high; low RR5 / high SKW5 / high PCV / low VCS / low VNAF = options agree with the short)")
            Z['yr'] = Z.t.dt.year
            for c in OPT:
                Sx = Z[Z[c].notna()]; q = pd.qcut(Sx[c].rank(method='first'), 5, labels=False); mm = Sx.groupby(q).net.mean()
                print(f"     {c:8s} {' '.join(f'{v:+.2%}' for v in mm.values)} (n {len(Sx):,})")
