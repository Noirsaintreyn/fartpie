"""969a (declared in IDEOLOGY before results): the expected-move channel's ridge, trained on tree trades with the tree's own target (peak before the 4h exit)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
B = pd.read_pickle('/home/claude/data938/b967.pkl'); B['yr'] = B.t.dt.year; B['half'] = np.where(B.yr.between(2019, 2021), 'train', 'test')
B['era'] = pd.cut(B.yr, [2017, 2019, 2021, 2022, 2024, 2026], labels=['18-19', '20-21', '22', '23-24', '25-26'])
PB = (B.rg_W == 1) & (B.rg_D == -1) & (B.rg_4h == 1) & (B.rg_1h == 1); RU = (B.dl_4h > .34) & (B.since_D > 3.38) & (B.since_D <= 4.48)
S = B[PB | RU].copy(); S['tier'] = np.where(PB[S.index], 'A pullback', 'B rule')
FEAT = ['ATRP', 'RVd', 'RVw', 'RVm', 'D20', 'D50', 'D200', 'R5', 'R20', 'LPX', 'LDV', 'FRNG', 'FVOL', 'HOUR', 'DIST']; LOGF = {'ATRP', 'RVd', 'RVw', 'RVm', 'FRNG', 'FVOL'}
X = S[FEAT].astype(float).copy()
for f in LOGF: X[f] = np.log(X[f].clip(lower=1e-8))
X = X.replace([np.inf, -np.inf], np.nan); ok = X.notna().all(axis=1); y = np.log1p(S.peak_X1.astype(float).clip(lower=0)); S['fc'] = np.nan; S['TOP'] = np.nan; coefs = []
for ms in pd.date_range('2019-01-01', '2026-10-01', freq='MS'):
    tr = ok & ~S.open_X1 & (S.exit_X1 < ms) & (S.t >= ms - pd.DateOffset(months=12)); te = ok & (S.t >= ms) & (S.t < ms + pd.DateOffset(months=1))
    if tr.sum() < 150 or te.sum() == 0: continue
    A = X[tr].values; mu, sd = A.mean(0), A.std(0); sd[sd == 0] = 1; Az = np.c_[np.ones(len(A)), (A - mu) / sd]
    beta = np.linalg.solve(Az.T @ Az + np.eye(Az.shape[1]), Az.T @ y[tr].values); P = Az @ beta; pt = np.c_[np.ones(te.sum()), (X[te].values - mu) / sd] @ beta
    S.loc[te, 'fc'] = np.expm1(pt); S.loc[te, 'TOP'] = (pt >= np.quantile(P, .8)).astype(float); coefs.append(beta[1:])
K = S[S.TOP.notna()].copy(); K['JUMP'] = K.peak_X1 >= .5 * K.fc
print(f"969a BIG-MOVE MATH TRAINED ON TREE TRADES: {len(K):,} tree trades with a forecast (from 2019; rolling 12 months of exited tree trades). TOP share {K.TOP.mean():.0%}.")
print(f"  forecast vs real peak: Spearman {K[['fc', 'peak_X1']].corr('spearman').iat[0, 1]:+.2f} (train years {K[K.half == 'train'][['fc', 'peak_X1']].corr('spearman').iat[0, 1]:+.2f}, test {K[K.half == 'test'][['fc', 'peak_X1']].corr('spearman').iat[0, 1]:+.2f})")
cb = pd.Series(np.mean(coefs, axis=0), index=FEAT).sort_values(key=abs, ascending=False); print("  average standardized weights (what it leans on): " + ', '.join(f"{k} {v:+.3f}" for k, v in cb.head(8).items()))
def m(g, x='X1'): return dict(n=len(g), win=(g[f'ret_{x}'] > 0).mean(), peak=g[f'peak_{x}'].median(), ret=g[f'ret_{x}'].mean(), w5=g[f'ret_{x}'].quantile(.05), p10=(g[f'peak_{x}'] >= .10).mean(), p20=(g[f'peak_{x}'] >= .20).mean(), hold=(g[f'hold_{x}'] / 78).median())
fmt = lambda d: f"n {d['n']:5d} win {d['win']:4.0%} peak {d['peak']:+6.2%} ret {d['ret']:+6.2%} worst5% {d['w5']:+6.1%} +10%pk {d['p10']:4.0%} +20%pk {d['p20']:4.0%} hold {d['hold']:4.1f}d"
for x in ('X1', 'X2'):
    print(f"\n== exit {x}")
    ok_all = True
    for h in ('train', 'test'):
        a, b = m(K[(K.half == h) & (K.TOP == 1)], x), m(K[(K.half == h) & (K.TOP == 0)], x); ok_all &= a['win'] > b['win'] and a['peak'] > b['peak'] and a['ret'] > b['ret']
        print(f"  {h:5s} TOP  {fmt(a)}\n  {h:5s} rest {fmt(b)}")
    ne = 0; es = []
    for e, g in K.groupby('era', observed=True):
        a, b = m(g[g.TOP == 1], x), m(g[g.TOP == 0], x)
        if a['n'] < 30: es.append(f"{e} n<30"); continue
        q = a['win'] > b['win'] and a['peak'] > b['peak'] and a['ret'] > b['ret']; ne += q; es.append(f"{e} {a['win']:.0%}/{a['peak']:+.1%}/{a['ret']:+.1%} vs {b['win']:.0%}/{b['peak']:+.1%}/{b['ret']:+.1%}{'*' if q else ''}")
    print(f"  eras (win/peak/ret TOP vs rest): " + ' ; '.join(es) + f" -> {'PASS' if ok_all and ne >= 4 else 'fail'} ({ne}/5)")
    for t in ('A pullback', 'B rule'):
        g = K[(K.tier == t) & (K.half == 'test')]; print(f"  {t} test: TOP {fmt(m(g[g.TOP == 1], x))}\n  {'':10s}       rest {fmt(m(g[g.TOP == 0], x))}")
    if x == 'X1': print(f"  JUMP rate (peak >= half the forecast): TOP {K[K.TOP == 1].JUMP.mean():.0%} vs rest {K[K.TOP == 0].JUMP.mean():.0%}")
    print("  by forecast fifth (test): " + ' ; '.join(f"Q{q + 1}: win {(g[f'ret_{x}'] > 0).mean():.0%} peak {g[f'peak_{x}'].median():+.1%} ret {g[f'ret_{x}'].mean():+.2%} +20%pk {(g[f'peak_{x}'] >= .2).mean():.0%}"
                                             for q, g in K[K.half == 'test'].groupby(pd.qcut(K[K.half == 'test'].fc, 5, labels=False))))
K.drop(columns=['stair']).to_pickle('/home/claude/data938/s969a.pkl')
