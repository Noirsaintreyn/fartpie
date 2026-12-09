"""Report 668 (declared in IDEOLOGY.md 668)."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import statsmodels.api as sm; from statsmodels.duration.hazard_regression import PHReg
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
REG, LV, ATR, CL, VO = pd.read_pickle(SP + 'panel660.pkl'); E = pd.read_pickle(SP + 'e667.pkl'); SEC = json.load(open(SP + 'sectors667.json'))
RET = CL.pct_change(); spy = RET['SPY']; secs = pd.Series({t: SEC.get(t) for t in CL.columns})
SI = {s: RET[secs.index[secs == s]].mean(1) for s in secs.dropna().unique()}
up = (RET > 0).astype(float).where(RET.notna()); dn = (RET < 0).astype(float).where(RET.notna())
F = {}
for W in (20, 60):
    pret = CL / CL.shift(W) - 1; idm = np.sign(pret) * (dn.rolling(W).mean() - up.rolling(W).mean()); F[f'PRET{W}'] = pret; F[f'ID{W}'] = idm
res60 = {}
for t in E.tk.unique():
    s = SEC.get(t); r = RET[t]; X = pd.concat([spy, SI[s] if s in SI else spy * 0], axis=1); X.columns = ['m', 's']
    cm = r.rolling(252).cov(X.m); vm = X.m.rolling(252).var(); cs = r.rolling(252).cov(X.s); vs = X.s.rolling(252).var()
    bm = (cm / vm).shift(60); bs = (cs / vs).shift(60).fillna(0) if s in SI else 0
    e = r - bm * X.m - (bs * X.s if s in SI else 0); res60[t] = e.rolling(60).sum() / (e.rolling(252).std().shift(60) * np.sqrt(60))
RES = pd.DataFrame(res60)
def g(M, t, d):
    try: return M.at[d, t]
    except KeyError: return np.nan
for k, M in F.items(): E[k] = [g(M, t, d) for t, d in zip(E.tk, E.d)]
E['RESMOM'] = [g(RES, t, d) for t, d in zip(E.tk, E.d)]; E['TOTMOM'] = E.PRET60
def tcl(A, B, c='R'):
    m1, m0 = A[c].mean(), B[c].mean(); gg = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x[c][x.s == 1] - m1).sum(), sb=(x[c][x.s == -1] - m0).sum())))
    se = np.sqrt(((gg.sa / len(A) - gg.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
for setn, S0 in (('HV', E[E.hv]), ('ALL', E)):
    print(f'\n=== {setn} (n {len(S0)})')
    for W in (20, 60):
        S = S0.dropna(subset=[f'PRET{W}', f'ID{W}']); med = S[S.split == 'train'][f'PRET{W}'].median()
        for half, sel, hyp in (('winners', S[f'PRET{W}'] >= med, '+'), ('losers', S[f'PRET{W}'] < med, '-')):
            H_ = S[sel]; q = H_[H_.split == 'train'][f'ID{W}'].quantile([1 / 3, 2 / 3]).values; cells = []; sg = {}
            for sp in ('train', 'test'):
                z = H_[H_.split == sp]; A = z[z[f'ID{W}'] <= q[0]]; B = z[z[f'ID{W}'] >= q[1]]; t_ = tcl(A, B); sg[sp] = (A.R.mean() - B.R.mean(), t_)
                cells.append(f"{sp}: continuous {A.R.mean():+.2f} v discrete {B.R.mean():+.2f} [t {t_:+.1f}] PK {A.PK.mean():.1f} v {B.PK.mean():.1f} (n {len(A)}/{len(B)})")
            ok = np.sign(sg['train'][0]) == np.sign(sg['test'][0]) and abs(sg['test'][1]) >= 3
            er = ' '.join(f"{e} {(lambda z: z[z[f'ID{W}']<=q[0]].R.mean()-z[z[f'ID{W}']>=q[1]].R.mean())(H_[H_.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26'))
            print(f'  ID{W} {half:7s} (hyp {hyp}) ' + ' || '.join(cells) + f' || era {er} PASS={ok}')
    for f in ('RESMOM', 'TOTMOM'):
        S = S0.dropna(subset=[f]); q = S[S.split == 'train'][f].quantile([1 / 3, 2 / 3]).values; cells = []; sg = {}
        for sp in ('train', 'test'):
            z = S[S.split == sp]; A = z[z[f] >= q[1]]; B = z[z[f] <= q[0]]; t_ = tcl(A, B); sg[sp] = (A.R.mean() - B.R.mean(), t_)
            cells.append(f"{sp}: top {A.R.mean():+.2f} v bottom {B.R.mean():+.2f} [t {t_:+.1f}] PK {A.PK.mean():.1f} v {B.PK.mean():.1f}")
        er = ' '.join(f"{e} {(lambda z: z[z[f]>=q[1]].R.mean()-z[z[f]<=q[0]].R.mean())(S[S.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26'))
        print(f'  {f:7s} (hyp +) ' + ' || '.join(cells) + f' || era {er} PASS={np.sign(sg["train"][0])==np.sign(sg["test"][0]) and abs(sg["test"][1])>=3}')
    S = S0.dropna(subset=['ID60', 'RESMOM', 'XH']).copy(); S['hold'] = (S.exit - S.t).dt.days.clip(lower=1)
    cols = ['ID60', 'RESMOM', 'XH']; tr = S[S.split == 'train']; mu, sd = tr[cols].mean(), tr[cols].std()
    out = []
    for sp in ('train', 'test'):
        z = S[S.split == sp]; m = PHReg(z.hold.values, ((z[cols] - mu) / sd).values, status=np.ones(len(z))).fit(); out.append(f"{sp} HR " + ', '.join(f"{c} {np.exp(b):.2f} [z {b/se:+.1f}]" for c, b, se in zip(cols, m.params, m.bse)))
    mtr = PHReg(tr.hold.values, ((tr[cols] - mu) / sd).values, status=np.ones(len(tr))).fit(); te = S[S.split == 'test'].copy(); te['lp'] = ((te[cols] - mu) / sd).values @ mtr.params
    q = np.quantile(mtr.params @ ((tr[cols] - mu) / sd).values.T, [1 / 3, 2 / 3]); A = te[te.lp <= q[0]]; B = te[te.lp >= q[1]]
    print(f'  COX hold length: ' + ' | '.join(out) + f' || test R predicted long-hold tercile {A.R.mean():+.2f} v short-hold {B.R.mean():+.2f} [t {tcl(A, B):+.1f}] (median hold {A.hold.median():.0f} v {B.hold.median():.0f} days)')
