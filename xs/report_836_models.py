"""836: other model classes and the research notes' inputs vs the live ridge on the expected-move flips (IDEOLOGY 836)."""
import sys, pickle, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
from sklearn.svm import SVR
from sklearn.linear_model import LogisticRegression
import torch; torch.set_num_threads(2)
sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
Dd = pickle.load(open('/home/claude/data833/flips836.pkl', 'rb')); A, SQ = Dd['A'], Dd['SQ']
BASE = EM.FEAT; NEW = ['AMI', 'VIX', 'VTS', 'V9', 'TSF', 'BLEN', 'BDD']; LOGF = EM.LOGF
def X_of(L, cols):
    X = L[cols].astype(float).copy()
    for f in LOGF & set(cols): X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan)
def zs(a, b):
    mu, sd = a.mean(0), a.std(0); sd[sd == 0] = 1; return (a - mu) / sd, (b - mu) / sd
def ridge(Xa, y, Xb, lam=1.0):
    Az, Bz = zs(Xa, Xb); Az = np.c_[np.ones(len(Az)), Az]; Bz = np.c_[np.ones(len(Bz)), Bz]
    beta = np.linalg.solve(Az.T @ Az + lam * np.eye(Az.shape[1]), Az.T @ y); return Bz @ beta, Az @ beta
def net(Xa, y, Xb, Sa=None, Sb=None, epochs=12, early=False, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    Az, Bz = zs(Xa, Xb); ym, ys = y.mean(), y.std() or 1; yt = (y - ym) / ys
    if Sa is not None:
        sm, ss = Sa.reshape(-1, 5).mean(0), Sa.reshape(-1, 5).std(0); ss[ss == 0] = 1; Sa = (Sa - sm) / ss; Sb = (Sb - sm) / ss
    class M(torch.nn.Module):
        def __init__(s):
            super().__init__(); s.g = torch.nn.GRU(5, 16, batch_first=True) if Sa is not None else None
            s.f = torch.nn.Sequential(torch.nn.Linear(Az.shape[1] + (16 if Sa is not None else 0), 32), torch.nn.ReLU(), torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        def forward(s, x, q=None):
            if s.g is not None: x = torch.cat([x, s.g(q)[1][0]], 1)
            return s.f(x).squeeze(1)
    m = M(); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-3 if Sa is None else 1e-4)
    T = lambda a: torch.tensor(np.asarray(a, np.float32))
    n = len(Az); tr = np.arange(int(n * .85)) if early else np.arange(n); va = np.arange(int(n * .85), n) if early else None
    xa, yy = T(Az), T(yt); qa = T(Sa) if Sa is not None else None; best, bst = 1e9, None
    for ep in range(40 if early else epochs):
        m.train(); perm = np.random.permutation(tr)
        for k in range(0, len(perm), 256):
            ix = perm[k:k + 256]; opt.zero_grad(); loss = ((m(xa[ix], qa[ix] if qa is not None else None) - yy[ix]) ** 2).mean(); loss.backward(); opt.step()
        if early:
            m.eval()
            with torch.no_grad(): vl = float(((m(xa[va]) - yy[va]) ** 2).mean())
            if vl < best - 1e-4: best, bst, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 5: break
    if bst is not None: m.load_state_dict(bst)
    m.eval()
    with torch.no_grad(): return m(T(Bz), T(Sb) if Sb is not None else None).numpy() * ys + ym
def svr(Xa, y, Xb):
    Xa, y = Xa[-6000:], y[-6000:]; Az, Bz = zs(Xa, Xb); ym, ys = y.mean(), y.std() or 1
    return SVR(C=1.0, epsilon=0.1, gamma='scale').fit(Az, (y - ym) / ys).predict(Bz) * ys + ym
def run_book(L, idx, pool=None):
    """walk-forward monthly. L = this book's flips (index into SQ via idx). pool = (Lp, flag) for the pooled ridge."""
    Xb_, Xf_ = X_of(L, BASE), X_of(L, BASE + NEW); y = np.log1p(L.run.values); okb = Xb_.notna().all(1).values; okf = Xf_.notna().all(1).values & okb
    P = {k: np.full(len(L), np.nan) for k in ('R', 'M1', 'M2', 'M3', 'F', 'P', 'META', 'R10')}; mon = L.t.dt.to_period('M')
    for m in sorted(mon.unique()):
        ms = m.to_timestamp(); trw = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=12))).values; te = (mon == m).values
        tr = trw & okf & np.isfinite(y); tb = te & okf
        if tr.sum() < 150 or not tb.any(): continue
        o = np.argsort(L.t.values[tr], kind='stable'); ti = np.where(tr)[0][o]                       # time order (for SVR cap / early stopping)
        Xa, Xt = Xb_.values[ti], Xb_.values[tb]; ya = y[ti]
        P['R'][tb], pin = ridge(Xa, ya, Xt)
        P['M1'][tb] = net(Xa, ya, Xt, early=True)
        P['M2'][tb] = svr(Xa, ya, Xt)
        P['M3'][tb] = net(Xa, ya, Xt, SQ[idx[ti]], SQ[idx[tb]], epochs=12)
        Fa, Ft = Xf_.values[ti], Xf_.values[tb]; P['F'][tb], _ = ridge(Fa, ya, Ft)
        if pool is not None:
            Lp, Xp, yp, okp = pool; trp = ((Lp.exit < ms) & (Lp.t >= ms - pd.DateOffset(months=12))).values & okp
            P['P'][tb], _ = ridge(Xp[trp], yp[trp], np.c_[Ft, np.full(tb.sum(), float(L.tf.iat[0] in ('1h',) and L.book.iat[0] == 'lc' or (L.tf.iat[0] == '4h')))])
        c80, c90 = np.quantile(pin, .8), np.quantile(pin, .9); cand_tr = pin >= c80; big = ya >= np.quantile(ya, .9)
        P['R10'][tb] = (P['R'][tb] >= c90).astype(float)
        if cand_tr.sum() >= 30 and big[cand_tr].any() and (~big[cand_tr]).any():
            Fz, Ftz = zs(Fa[cand_tr], Ft); lg = LogisticRegression(C=1.0, max_iter=500).fit(Fz, big[cand_tr]); pr_tr = lg.predict_proba(Fz)[:, 1]
            P['META'][tb] = ((P['R'][tb] >= c80) & (lg.predict_proba(Ftz)[:, 1] >= np.median(pr_tr))).astype(float)
    return P
OUT = {}; t0 = time.time()
for univ in ('sc', 'lc'):
    U = A[A.book == univ]; Xp = X_of(U, BASE + NEW); flag = ((U.tf == '1h') & (U.book == 'lc') | (U.tf == '4h')).astype(float).values
    pool = (U, np.c_[Xp.values, flag], np.log1p(U.run.values), Xp.notna().all(1).values & np.isfinite(np.log1p(U.run.values)))
    for tf in sorted(U.tf.unique()):
        L = U[U.tf == tf]; idx = L.index.values; L = L.reset_index(drop=True)
        OUT[(univ, tf)] = (L, run_book(L, idx, pool)); print(f"done {univ} {tf} in {time.time() - t0:.0f}s", flush=True)
        pickle.dump(OUT, open('/home/claude/data833/r836.pkl', 'wb'))
def boot(Z, col, n=500, seed=1):
    rng = np.random.default_rng(seed); ms = Z.m.unique(); g = {m: Z.index[Z.m == m].values for m in ms}; w = 0
    for _ in range(n):
        ix = np.concatenate([g[m] for m in rng.choice(ms, len(ms))]); s = Z.loc[ix]
        w += spearmanr(s[col], s.run)[0] > spearmanr(s.R, s.run)[0]
    return w / n
for (univ, tf), (L, P) in OUT.items():
    Z = L.copy()
    for k, v in P.items(): Z[k] = v
    Z = Z.dropna(subset=['R', 'M1', 'M2', 'M3', 'F']).reset_index(drop=True); Z['m'] = Z.t.dt.to_period('M')
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if univ == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['big'] = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9))
    print(f"\n{univ} {tf}: scored {len(Z):,} ({Z.t.min():%Y-%m} ->)")
    for nm, col in (('ridge (live)', 'R'), ('M1 neural net', 'M1'), ('M2 SVR', 'M2'), ('M3 GRU sequence', 'M3'), ('F ridge + new inputs', 'F'), ('P pooled ridge', 'P')):
        if Z[col].isna().all(): continue
        q = Z.groupby('era')[col].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); top, bot = Z[q == 5], Z[q == 1]
        eras = ' '.join(f"{e} {spearmanr(g[col], g.run)[0]:+.2f}" for e, g in Z.groupby('era') if len(g) >= 30)
        bp = '' if col == 'R' else f" | P(better) {boot(Z, col):.0%}"
        print(f"   {nm:22s} rho {spearmanr(Z[col], Z.run)[0]:+.3f} [{eras}] | catch {Z.big[q == 5].mean() / max(Z.big.mean(), 1e-9) * .2:.0%}"[:0] +
              f"   {nm:22s} rho {spearmanr(Z[col], Z.run)[0]:+.3f} [{eras}] | catch {Z[Z.big].index.isin(top.index).mean():.0%} | median top {top.run.median():.1%} vs bottom {bot.run.median():.1%}{bp}")
    for nm, col in (('ridge top tenth', 'R10'), ('META filter (top fifth -> half)', 'META')):
        s = Z[Z[col] == 1]
        print(f"   {nm:32s} picks {len(s):,} ({len(s) / len(Z):.0%}) | median run {s.run.median():.1%} | big-run share {s.big.mean():.0%} | +30% {(s.run >= .3).mean():.0%} | +2% {(s.run >= .02).mean():.0%}")
