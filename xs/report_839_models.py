"""839: base vs base + indicator inputs, ridge 12m and NN + BiLSTM 24m (IDEOLOGY 839)."""
import sys, pickle, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
src = open('/home/claude/fartpie/xs/report_837a_models.py').read(); exec(src[:src.index('def run(book, tf):')])
F = pd.read_pickle('/home/claude/data833/feats839.pkl'); NEW = list(F.columns)
def newX(L):
    Z = F.loc[L['ix']].reset_index(drop=True).astype(float).copy()
    for c in ('V5', 'RVOLD', 'YZ'): Z[c] = np.log(Z[c].clip(lower=1e-3))
    for c in ('VWD', 'VWW', 'VWM', 'E9', 'E21', 'E50', 'ESP'): Z[c] = Z[c].clip(-10, 10)
    return Z.replace([np.inf, -np.inf], np.nan).values
def run(book, tf):
    U = A[(A.book == book) & (A.tf == tf) & (A.side == 1)]; idx = U.index.values; L = U.reset_index().rename(columns={'index': 'ix'})
    Xb = X_of(L).values; Xn = np.c_[Xb, newX(L)]; y = np.log1p(L.run.values); ok = np.isfinite(Xn).all(1) & np.isfinite(y); mon = L.t.dt.to_period('M')
    P = {k: np.full(len(L), np.nan) for k in ('R12', 'R12N', 'HYB24', 'HYB24N')}; t0 = time.time()
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tb = (mon == mo).values & ok
        if not tb.any(): continue
        for w, keys in ((12, ('R12', 'R12N')), (24, ('HYB24', 'HYB24N'))):
            tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=w))).values & ok
            if tr.sum() < 150: continue
            ti = np.where(tr)[0][np.argsort(L.t.values[tr], kind='stable')][-12000:]
            if w == 12: P['R12'][tb] = ridge(Xb[ti], y[ti], Xb[tb])[0]; P['R12N'][tb] = ridge(Xn[ti], y[ti], Xn[tb])[0]
            else:
                P['HYB24'][tb] = np.mean([fit_net(Xb[ti], y[ti], Xb[tb], SQ[idx[ti]], SQ[idx[tb]], seed=s) for s in (0, 1)], 0)
                P['HYB24N'][tb] = np.mean([fit_net(Xn[ti], y[ti], Xn[tb], SQ[idx[ti]], SQ[idx[tb]], seed=s) for s in (0, 1)], 0)
        print(f"  {book} {tf} {mo} ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump((L, P), open(f'/home/claude/data833/r839_{book}_{tf}.pkl', 'wb'))
for spec in sys.argv[1:]:
    b, t = spec.split(':'); run(b, t); print('FINISHED', spec, flush=True)
