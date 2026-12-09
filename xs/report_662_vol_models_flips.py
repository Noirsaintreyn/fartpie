"""Report 662 (declared in IDEOLOGY.md 662)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
from arch import arch_model; from scipy.stats import spearmanr; import statsmodels.api as sm
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl')
# --- name-day GK vol + HAR regressors
rows = []; PER = {}
for tk, q in RAW.items():
    if tk in ('SPY', 'QQQ', 'IWM', 'RSP'): continue
    q = q[(q.close > 0) & (q.low > 0) & (q.open > 0)].copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    if len(q) < 400: continue
    gkv = (0.5 * np.log(q.high / q.low) ** 2 - (2 * np.log(2) - 1) * np.log(q.close / q.open) ** 2).clip(lower=1e-8)
    lg = np.log(np.sqrt(gkv)); d = pd.DataFrame(dict(d1=lg, w5=np.log(np.sqrt(gkv.rolling(5).mean())), m22=np.log(np.sqrt(gkv.rolling(22).mean()))), index=q.index)
    d['y20'] = np.log(np.sqrt(gkv.rolling(20).mean().shift(-20))); d['tk'] = tk; PER[tk] = (q, gkv, d)
    rows.append(d[(d.index.year >= 2019) & (d.index.year <= 2021)].dropna().iloc[::5])
Tr = pd.concat(rows); har = sm.OLS(Tr.y20, sm.add_constant(Tr[['d1', 'w5', 'm22']])).fit(); print('HAR (pooled train) coefs', har.params.round(3).to_dict(), 'R2', round(har.rsquared, 3), flush=True)
ev = []
for tk, (q, gkv, d) in PER.items():
    reg, lv, a, _ = run_state_machine(q[['high', 'low', 'close']]); reg = np.asarray(reg); a = np.asarray(a); op = q.open.values; cl = q.close.values; hi = q.high.values; ix = q.index
    dv = (q.close * q.volume).rolling(20).median().values; lr = np.log(q.close).diff().values * 100
    harf = np.exp(har.predict(sm.add_constant(d[['d1', 'w5', 'm22']], has_constant='add')).values); gk20 = np.sqrt(gkv.rolling(20).mean()).values
    for i in np.where((reg[1:] == 1) & (reg[:-1] != 1))[0] + 1:
        if i < 260 or i + 2 >= len(q) or not a[i] > 0: continue
        nz = np.where(reg[i + 1:] != 1)[0]
        if not len(nz) or i + 2 + nz[0] >= len(q): continue
        j = i + 1 + nz[0]; atrp = a[i] / cl[i]; hv = (atrp >= 0.0665) and (dv[i] >= 5e5)
        e = op[i + 1]; R = ((op[j + 1] / e - 1) - 0.0008) / atrp; PK = (hi[i + 1:j + 1].max() - cl[i]) / a[i]
        rv_hold = np.nanstd(lr[i + 1:j + 2]) / 100 if j - i >= 3 else np.nan
        ev.append(dict(tk=tk, t=ix[i], hv=hv, atrp=atrp, GK=gk20[i], HARF=harf[i], R=R, PK=PK, rvh=rv_hold, i=i))
E = pd.DataFrame(ev); print(f'flips {len(E)} (high-vol gate {int(E.hv.sum())})', flush=True)
# GJR per flip for the high-vol set + a 4,000-flip random sample of the rest
rng = np.random.default_rng(1); pick = E.hv | (rng.random(len(E)) < 4000 / max((~E.hv).sum(), 1))
gj = np.full(len(E), np.nan)
for k in np.where(pick)[0]:
    r = E.iloc[k]; q = PER[r.tk][0]; ret = np.log(q.close).diff().dropna().values[:r.i][-750:] * 100
    if len(ret) < 300: continue
    try:
        m = arch_model(ret, vol='GARCH', p=1, o=1, q=1, dist='t', mean='Constant').fit(disp='off'); f = m.forecast(horizon=20, reindex=False).variance.values[-1]; gj[k] = np.sqrt(f.mean()) / 100
    except Exception: pass
E['GJRF'] = gj; E['XH'] = E.HARF / E.atrp; E['XG'] = E.GJRF / E.atrp; E['XK'] = E.GK / E.atrp
yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26'); E['mon'] = E.t.dt.to_period('M')
for c in ('R', 'PK'): E[c] = E[c].clip(-30, 60)
E.to_pickle(SP + 'e662.pkl')
z = E.dropna(subset=['rvh', 'HARF', 'GJRF'])
print(f'\nSANITY realized daily vol during the hold (n {len(z)}): Spearman with ATRP {spearmanr(z.atrp, z.rvh)[0]:+.2f}, GK20 {spearmanr(z.GK, z.rvh)[0]:+.2f}, HARF {spearmanr(z.HARF, z.rvh)[0]:+.2f}, GJRF {spearmanr(z.GJRF, z.rvh)[0]:+.2f}; expansion rvh/ATRP vs XH {spearmanr(z.XH, z.rvh/z.atrp)[0]:+.2f}, XG {spearmanr(z.XG, z.rvh/z.atrp)[0]:+.2f}, XK {spearmanr(z.XK, z.rvh/z.atrp)[0]:+.2f}')
def tcl(A, B, c):
    m1, m0 = A[c].mean(), B[c].mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x[c][x.s == 1] - m1).sum(), sb=(x[c][x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
for setn, S0 in (('HIGH-VOL gate', E[E.hv]), ('ALL flips', E)):
    print(f'\n=== {setn} (n {len(S0)}); base train|test: PK {S0[S0.split=="train"].PK.mean():.2f}|{S0[S0.split=="test"].PK.mean():.2f} ATR, REACH3 {(S0[S0.split=="train"].PK>=3).mean():.0%}|{(S0[S0.split=="test"].PK>=3).mean():.0%}, R {S0[S0.split=="train"].R.mean():+.2f}|{S0[S0.split=="test"].R.mean():+.2f}')
    for f in ('XH', 'XG', 'XK', 'HARF', 'GJRF'):
        S = S0.dropna(subset=[f]).copy(); S['RE3'] = (S.PK >= 3).astype(float)
        if (S.split == 'train').sum() < 60: print(f'  {f}: n too small'); continue
        q = S[S.split == 'train'][f].quantile([1 / 3, 2 / 3]).values; out = []
        for sp in ('train', 'test'):
            zz = S[S.split == sp]; A = zz[zz[f] >= q[1]]; B = zz[zz[f] <= q[0]]
            out.append(f"{sp}: PK {A.PK.mean():.2f} v {B.PK.mean():.2f} [t {tcl(A,B,'PK'):+.1f}] REACH3 {A.RE3.mean():.0%} v {B.RE3.mean():.0%} [t {tcl(A,B,'RE3'):+.1f}] R {A.R.mean():+.2f} v {B.R.mean():+.2f} [t {tcl(A,B,'R'):+.1f}]")
        er = ' '.join(f"{e} {(lambda zz: zz[zz[f]>=q[1]].PK.mean()-zz[zz[f]<=q[0]].PK.mean())(S[S.era==e]):+.2f}" for e in ('18', '19-21', '22-23', '24-26'))
        print(f'  {f:5s} top v bottom tercile  ' + ' || '.join(out) + f'  || PK diff by era {er}')
