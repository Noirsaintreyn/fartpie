"""907 tests H1-H6 (declared in IDEOLOGY before results). Run from the repo root: python3 xs/report_907b_tests.py"""
import numpy as np, pandas as pd, warnings, statsmodels.api as sm, pickle
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore')
d = pd.read_pickle('/home/claude/data907/out/flips907.pkl'); F1, F2 = d['F1'], d['F2']
ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
def prep(F, daily=False):
    F = F[F.mfe_atr.notna() & np.isfinite(F.mfe_atr)].copy()
    if daily: F = F[~F.open_trade]
    F['y'] = F.mfe_atr.clip(lower=0); F['ly'] = np.log1p(F.y); y = F.entry.dt.year
    F['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); F['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4]); F['mon'] = F.entry.dt.strftime('%Y-%m')
    F['A'] = (F.NQ_st == 1).astype(int) + (F.ES_st == 1) + (F.sec_st == 1) + ((F.own_wst if daily else F.own_st) == 1)
    F['oroom'] = F.own_wroom if daily else F.own_room
    for c in ('oroom', 'sec_pass', 'idx_pass'):
        lo, hi = F[c].quantile([.01, .99]); F[c] = F[c].clip(lo, hi)
    F['lATRP'] = np.log(F.ATRP15); F['lRV'] = np.log(F.RVOL15.clip(lower=.05)); F['lYZ'] = np.log(F.yz20)
    F['PR'] = F[['oroom', 'sec_pass', 'idx_pass']].min(axis=1, skipna=False); return F
def cl_ols(F, ycol, xcols):
    X = F[xcols].astype(float); m = X.notna().all(axis=1) & F[ycol].notna(); X = sm.add_constant(X[m]); r = sm.OLS(F.loc[m, ycol].astype(float), X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(F.loc[m, 'mon'])[0]})
    return r, int(m.sum())
def srank_t(F, x):
    """Spearman via OLS of rank(y) on rank(x), month-clustered t."""
    G = F[[x, 'y', 'mon']].dropna(); G = G.assign(ry=G.y.rank(pct=True), rx=G[x].rank(pct=True))
    if len(G) < 30 or G.rx.nunique() < 2: return np.nan, np.nan, len(G)
    r = sm.OLS(G.ry, sm.add_constant(G.rx)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(G.mon)[0]}); return stats.spearmanr(G[x], G.y)[0], r.tvalues['rx'], len(G)
RES = {}
for lab, F in (('15m', prep(F1[F1.track == '15m'])), ('1h', prep(F1[F1.track == '1h'])), ('daily', prep(F2, True))):
    print(f'\n################ {lab} flips: n {len(F)}  {F.entry.min():%Y-%m} .. {F.entry.max():%Y-%m}  median MFE {F.y.median():.2f} ATR, mean {F.y.mean():.2f}; reach 1/2/3 ATR {(F.y >= 1).mean():.0%} / {(F.y >= 2).mean():.0%} / {(F.y >= 3).mean():.0%}')
    out = {}
    # H1
    print(' H1 tree alignment A (NQ, ES, sector, stock' + (' weekly' if lab == 'daily' else '') + ' bull count) vs MFE_ATR')
    print('   A:      ' + ' | '.join(f"{a}: n {int((F.A == a).sum())} med {F[F.A == a].y.median():.2f} mean {F[F.A == a].y.mean():.2f} ret {F[F.A == a].ret.mean():+.2%}" for a in range(5)))
    rho, t, n = srank_t(F, 'A'); tr = srank_t(F[F.half == 'train'], 'A'); te = srank_t(F[F.half == 'test'], 'A')
    hi, lo = F[F.A == 4], F[F.A <= 1]; g = F[(F.A == 4) | (F.A <= 1)].assign(hi=lambda z: (z.A == 4).astype(int)); rr, _ = cl_ols(g, 'y', ['hi'])
    ok = t >= 2 and tr[0] > 0 and te[0] > 0; out['H1'] = (rho, t, tr[0], te[0], ok)
    print(f"   Spearman {rho:+.3f} t {t:.2f} | train {tr[0]:+.3f} (t {tr[1]:.2f}) test {te[0]:+.3f} (t {te[1]:.2f}) | A=4 minus A<=1: {hi.y.mean() - lo.y.mean():+.2f} ATR (t {rr.tvalues['hi']:.2f}) -> {'PASS' if ok else 'fail'}")
    print('   by era (Spearman): ' + ' '.join(f"{e} {srank_t(F[F.era == e], 'A')[0]:+.3f}" for e in ERAS))
    # H2
    print(' H2 passed-down room: log(1+MFE_ATR) ~ own room + log ATRP + log flip-bar RVOL + log YZ20 + index room + sector room (month-clustered)')
    xs = ['oroom', 'lATRP', 'lRV', 'lYZ', 'idx_pass', 'sec_pass']
    for nm, G in (('all', F), ('train', F[F.half == 'train']), ('test', F[F.half == 'test'])):
        r, n = cl_ols(G, 'ly', xs); print(f"   {nm:5s} n {n:5d} R2 {r.rsquared:.3f} | " + ' '.join(f"{c} {r.params[c]:+.3f}(t {r.tvalues[c]:.1f})" for c in xs))
        if nm == 'all': ra = r
        if nm == 'train': rt = r
        if nm == 'test': rs = r
    if lab == 'daily':
        r, n = cl_ols(F, 'ly', xs[1:]); print(f"   no-own-room spec (all daily flips) n {n} | " + ' '.join(f"{c} {r.params[c]:+.3f}(t {r.tvalues[c]:.1f})" for c in xs[1:]))
    for c in ('idx_pass', 'sec_pass'):
        ok = ra.tvalues[c] >= 2 and rt.params[c] > 0 and rs.params[c] > 0; out['H2_' + c] = (ra.params[c], ra.tvalues[c], rt.params[c], rs.params[c], ok); print(f"   {c}: {'PASS' if ok else 'fail'}")
    rho, t, n = srank_t(F, 'PR'); print(f"   PR = min(own, sector, index room): Spearman {rho:+.3f} t {t:.2f} n {n} | by era " + ' '.join(f"{e} {srank_t(F[F.era == e], 'PR')[0]:+.3f}" for e in ERAS))
    q = F.dropna(subset=['PR']).copy(); q['PRq'] = pd.qcut(q.PR, 5, labels=False, duplicates='drop')
    print('   PR quintile -> median MFE / reach 2 ATR: ' + ' | '.join(f"Q{int(k) + 1} {g.y.median():.2f} / {(g.y >= 2).mean():.0%}" for k, g in q.groupby('PRq')))
    # H3
    print(' H3 top nodes and macro regime as partitions: mean MFE_ATR (median) | return | n ; Kruskal-Wallis p ; H1 slope inside each group')
    for col in ('TNX_st', 'CL_st', 'GC_st', 'QUAD', 'FED', 'CURVE', 'SLOPE', 'CREDIT'):
        G = F.dropna(subset=[col]); grp = [g.y.values for _, g in G.groupby(col) if len(g) >= 20]; p = stats.kruskal(*grp).pvalue if len(grp) >= 2 else np.nan
        cells = []
        for k, g in G.groupby(col):
            if len(g) < 20: continue
            trd = g[g.half == 'train'].y.mean() - F[F.half == 'train'].y.mean(); ted = g[g.half == 'test'].y.mean() - F[F.half == 'test'].y.mean()
            cells.append(f"{k}: {g.y.mean():.2f} ({g.y.median():.2f}) {g.ret.mean():+.2%} n{len(g)} gap tr/te {trd:+.2f}/{ted:+.2f} A-slope {srank_t(g, 'A')[0]:+.2f}")
        print(f"   {col:7s} KW p {p:.3f} | " + ' || '.join(cells))
    # H4
    print(' H4 flip-grade parts vs MFE_ATR (Spearman, month-clustered t):')
    for c, nm in (('ATRP15', 'ATRP'), ('RVOL15', 'flip-bar RVOL'), ('yz20', 'YZ20')):
        rho, t, n = srank_t(F, c); tr = srank_t(F[F.half == 'train'], c)[0]; te = srank_t(F[F.half == 'test'], c)[0]
        print(f"   {nm:14s} {rho:+.3f} t {t:5.2f} | train {tr:+.3f} test {te:+.3f} | eras " + ' '.join(f"{e} {srank_t(F[F.era == e], c)[0]:+.3f}" for e in ERAS)); out['H4_' + nm] = (rho, t, tr, te)
    # H5 ladder
    print(' H5 probability ladder (logistic refit monthly on the most recent flips with known outcomes; Brier skill vs rolling base rate, AUC)')
    feat = ['A', 'oroom', 'sec_pass', 'idx_pass', 'lATRP', 'lRV', 'lYZ', 'TNX_st', 'CL_st', 'GC_st']
    Z = pd.get_dummies(F[['QUAD', 'CREDIT', 'SLOPE']].astype(str), dtype=float); Fz = pd.concat([F[feat + ['y', 'entry', 'exit', 'half', 'era', 'mon']], Z], axis=1); fz = feat + list(Z.columns)
    look = 1500 if lab != 'daily' else 1500; mins = 1000 if lab != 'daily' else 300
    for k in (1, 2, 3):
        P, Pb, Y, H, E = [], [], [], [], []
        for m in sorted(Fz.mon.unique()):
            ms = pd.Timestamp(m + '-01'); tr_ = Fz[(Fz.exit < ms)].tail(look); te_ = Fz[Fz.mon == m]
            if len(tr_) < mins or not len(te_): continue
            med = tr_[fz].median(); Xtr = tr_[fz].fillna(med).values; Xte = te_[fz].fillna(med).values; ytr = (tr_.y >= k).astype(int).values
            if ytr.min() == ytr.max(): continue
            sc = StandardScaler().fit(Xtr); mdl = LogisticRegression(C=.5, max_iter=500).fit(sc.transform(Xtr), ytr)
            P += list(mdl.predict_proba(sc.transform(Xte))[:, 1]); Pb += [ytr.mean()] * len(te_); Y += list((te_.y >= k).astype(int)); H += list(te_.half); E += list(te_.era)
        R = pd.DataFrame(dict(p=P, b=Pb, y=Y, half=H, era=E))
        def bss(x): return 1 - ((x.p - x.y) ** 2).mean() / ((x.b - x.y) ** 2).mean() if len(x) > 20 else np.nan
        def auc(x): return roc_auc_score(x.y, x.p) if len(x) > 20 and x.y.nunique() == 2 else np.nan
        tr, te = R[R.half == 'train'], R[R.half == 'test']
        print(f"   reach {k} ATR: n {len(R)} base {R.y.mean():.0%} | Brier skill all {bss(R):+.3f} train {bss(tr):+.3f} test {bss(te):+.3f} | AUC all {auc(R):.3f} train {auc(tr):.3f} test {auc(te):.3f}"
              f"{'  PASS' if k == 2 and bss(tr) > 0 and bss(te) > 0 else ''} | eras BSS " + ' '.join(f"{e} {bss(R[R.era == e]):+.3f}" for e in ERAS))
        R['bin'] = pd.cut(R.p, [0, .1, .2, .3, .4, .5, .6, .8, 1.0])
        print('      calibration (predicted -> realised): ' + ' '.join(f"{iv}: {g.y.mean():.0%} n{len(g)}" for iv, g in R.groupby('bin') if len(g) >= 30))
        out[f'H5_{k}'] = (bss(R), bss(tr), bss(te), auc(R))
    RES[lab] = (out, F)
pickle.dump({k: v[0] for k, v in RES.items()}, open('/home/claude/data907/out/r907b.pkl', 'wb'))
