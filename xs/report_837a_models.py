"""837 A-C: lookback windows for ridge / MLP / hybrid (MLP + BiLSTM), top-fifth classification targets, on BULL flips. Saves predictions per book."""
import sys, pickle, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import torch; torch.set_num_threads(1)
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, '/home/claude/wt_main'); import expmove as EM
Dd = pickle.load(open('/home/claude/data833/flips837.pkl', 'rb')); A, SQ = Dd['A'], Dd['SQ']
BASE = EM.FEAT
def X_of(L):
    X = L[BASE].astype(float).copy()
    for f in EM.LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
    return X.replace([np.inf, -np.inf], np.nan)
def zs(a, b):
    mu, sd = a.mean(0), a.std(0); sd[sd == 0] = 1; return (a - mu) / sd, (b - mu) / sd
def ridge(Xa, y, Xb):
    Az, Bz = zs(Xa, Xb); Az = np.c_[np.ones(len(Az)), Az]; Bz = np.c_[np.ones(len(Bz)), Bz]
    beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y); return Bz @ beta, Az @ beta
T = lambda a: torch.tensor(np.asarray(a, np.float32))
class Net(torch.nn.Module):
    def __init__(s, nx, seq):
        super().__init__(); s.l = torch.nn.LSTM(5, 16, batch_first=True, bidirectional=True) if seq else None
        s.f = torch.nn.Sequential(torch.nn.Linear(nx + (32 if seq else 0), 32), torch.nn.ReLU(), torch.nn.Linear(32, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    def forward(s, x, q=None):
        if s.l is not None: h = s.l(q)[1][0]; x = torch.cat([x, h[0], h[1]], 1)
        return s.f(x).squeeze(1)
def fit_net(Xa, ya, Xb, Sa=None, Sb=None, cls=False, seed=0, epochs=8, early=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); Az, Bz = zs(Xa, Xb)
    if cls: yt = ya.astype(np.float32)
    else: ym, ys = ya.mean(), ya.std() or 1; yt = (ya - ym) / ys
    if Sa is not None:
        sm, ss = Sa.reshape(-1, 5).mean(0), Sa.reshape(-1, 5).std(0); ss[ss == 0] = 1; Sa, Sb = (Sa - sm) / ss, (Sb - sm) / ss
    m = Net(Az.shape[1], Sa is not None); opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4 if Sa is not None else 1e-3)
    lossf = torch.nn.BCEWithLogitsLoss() if cls else torch.nn.MSELoss()
    n = len(Az); tr = np.arange(int(n * .85)) if early else np.arange(n); va = np.arange(int(n * .85), n)
    xa, yy = T(Az), T(yt); qa = T(Sa) if Sa is not None else None; best, bst, bad = 1e9, None, 0
    for ep in range(40 if early else epochs):
        m.train(); perm = rng.permutation(tr)
        for k in range(0, len(perm), 512):
            ix = perm[k:k + 512]; opt.zero_grad(); lossf(m(xa[ix], qa[ix] if qa is not None else None), yy[ix]).backward(); opt.step()
        if early:
            m.eval()
            with torch.no_grad(): vl = float(lossf(m(xa[va]), yy[va]))
            if vl < best - 1e-4: best, bst, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 5: break
    if bst is not None: m.load_state_dict(bst)
    m.eval()
    with torch.no_grad(): return m(T(Bz), T(Sb) if Sb is not None else None).numpy()
def run(book, tf):
    U = A[(A.book == book) & (A.tf == tf) & (A.side == 1)]; idx = U.index.values; L = U.reset_index(drop=True)
    X = X_of(L).values; y = np.log1p(L.run.values); ok = np.isfinite(X).all(1) & np.isfinite(y); mon = L.t.dt.to_period('M')
    keys = [f'{m}{w}' for m in ('R', 'MLP', 'HYB') for w in (6, 12, 24)] + ['HCLS12', 'LOG12']; P = {k: np.full(len(L), np.nan) for k in keys}; t0 = time.time()
    for mo in sorted(mon.unique()):
        ms = mo.to_timestamp(); tb = (mon == mo).values & ok
        if not tb.any(): continue
        for w in (6, 12, 24):
            tr = ((L.exit < ms) & (L.t >= ms - pd.DateOffset(months=w))).values & ok
            if tr.sum() < 150: continue
            ti = np.where(tr)[0][np.argsort(L.t.values[tr], kind='stable')][-12000:]; Xa, ya, Xt = X[ti], y[ti], X[tb]
            P[f'R{w}'][tb], pin = ridge(Xa, ya, Xt)
            P[f'MLP{w}'][tb] = np.mean([fit_net(Xa, ya, Xt, seed=s, early=True) for s in (0, 1)], 0)
            P[f'HYB{w}'][tb] = np.mean([fit_net(Xa, ya, Xt, SQ[idx[ti]], SQ[idx[tb]], seed=s) for s in (0, 1)], 0)
            if w == 12:
                lab = ya >= np.quantile(ya, .8)
                P['HCLS12'][tb] = np.mean([fit_net(Xa, lab, Xt, SQ[idx[ti]], SQ[idx[tb]], cls=True, seed=s) for s in (0, 1)], 0)
                Az, Bz = zs(Xa, Xt); P['LOG12'][tb] = LogisticRegression(C=1.0, max_iter=500).fit(Az, lab).decision_function(Bz)
        print(f"  {book} {tf} {mo} done ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump((L, P), open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'wb'))
for spec in sys.argv[1:]:
    b, t = spec.split(':'); run(b, t); print('FINISHED', spec, flush=True)
