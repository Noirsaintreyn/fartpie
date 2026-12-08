"""Report 654 (declared in IDEOLOGY.md 654)."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); from ripser import ripser; from sklearn.metrics import roc_auc_score
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
m = pd.read_parquet(SP + 'macro_daily.parquet'); m['ts'] = pd.to_datetime(m.ts); C = m.pivot(index='ts', columns='symbol', values='close')[['SPY', 'QQQ', 'IWM', 'RSP']].dropna()
LR = np.log(C).diff().dropna(); W = 50; out = []
for k in range(W, len(LR) + 1):
    X = LR.values[k - W:k]; dg = ripser(X, maxdim=1)['dgms'][1]
    L = dg[:, 1] - dg[:, 0] if len(dg) else np.array([0.0]); out.append((LR.index[k - 1], (L ** 2).sum() / 4, np.sqrt((L ** 3).sum() / 12)))
T = pd.DataFrame(out, columns=['d', 'L1', 'L2']).set_index('d')
spy = C.SPY; vol = np.log(spy).diff().rolling(21).std(); T['vol'] = vol.reindex(T.index); T['shape'] = T.L1 / T.vol ** 4
fwd = pd.Series([(spy.iloc[i:i + 61].min() / spy.iloc[i] - 1) if i + 60 < len(spy) else np.nan for i in range(len(spy))], index=spy.index)
T['dd60'] = fwd.reindex(T.index); T['crash'] = (T.dd60 <= -0.10).astype(float); T.loc[T.dd60.isna(), 'crash'] = np.nan
T['pct'] = T.L1.rolling(252, min_periods=120).rank(pct=True); T['vpct'] = T.vol.rolling(252, min_periods=120).rank(pct=True)
yr = T.index.year; T['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); T.to_pickle(SP + 't654.pkl')
print(f'days {len(T)} {T.index[0].date()}..{T.index[-1].date()}; corr(L1, vol^2) {np.corrcoef(T.L1, T.vol**2)[0,1]:.2f}')
print('crash days share (>=10% SPY drawdown within 60d): ' + ' '.join(f"{y} {g.crash.mean()*100:.0f}%" for y, g in T.dropna(subset=['crash']).groupby(T.dropna(subset=['crash']).index.year)))
print('\nP1 AUC for a >=10% drawdown in the next 60 sessions: train | test')
for c in ('L1', 'L2', 'vol', 'shape', 'pct'):
    print(f'  {c:6s} ' + ' | '.join(f"{roc_auc_score(z.crash, z[c]):.3f}" for z in (T[(T.split==sp)].dropna(subset=['crash', c]) for sp in ('train', 'test'))))
print('  episodes: TDA L1 pct and vol pct 20 sessions before each crash start (first day dd60<=-10% after 30 clear days):')
cs = T.crash.fillna(0).values; starts = [i for i in range(30, len(T)) if cs[i] == 1 and cs[i - 30:i].sum() == 0]
for i in starts: print(f'    {T.index[i].date()}: L1 pct {T.pct.iloc[max(i-20,0)]:.2f} -> {T.pct.iloc[i]:.2f}; vol pct {T.vpct.iloc[max(i-20,0)]:.2f} -> {T.vpct.iloc[i]:.2f}')
E = pd.read_pickle(SP + 'e652.pkl'); E['pct'] = T.pct.reindex(E.t.values).values; E['vpct'] = T.vpct.reindex(E.t.values).values; E = E.dropna(subset=['pct'])
yr = E.t.dt.year; E['split'] = np.where((yr >= 2019) & (yr <= 2021), 'train', 'test'); E['mon'] = E.t.dt.to_period('M'); E['era'] = np.select([yr <= 2018, yr <= 2021, yr <= 2023], ['18', '19-21', '22-23'], '24-26')
def tcl(A, B):
    m1, m0 = A.ret.mean(), B.ret.mean(); g = pd.concat([A.assign(s=1), B.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x.ret[x.s == 1] - m1).sum(), sb=(x.ret[x.s == -1] - m0).sum())))
    se = np.sqrt(((g.sa / len(A) - g.sb / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
print('\nP2 flips: TDA pct top tercile minus bottom tercile (>=2/3 vs <=1/3), mean R')
for nm, sd in (('LONG', 1), ('SHORT', -1)):
    S = E[E.side == sd]; out = []
    for sp in ('train', 'test'):
        z = S[S.split == sp]; A = z[z.pct >= 2 / 3]; B = z[z.pct <= 1 / 3]; out.append(f"{sp} hi {A.ret.mean():+.2f} (n {len(A)}) lo {B.ret.mean():+.2f} (n {len(B)}) diff {A.ret.mean()-B.ret.mean():+.2f} [t {tcl(A, B):+.1f}]")
    print(f'  {nm}: ' + ' | '.join(out) + '   era ' + ' '.join(f"{e} {S[(S.era==e)&(S.pct>=2/3)].ret.mean()-S[(S.era==e)&(S.pct<=1/3)].ret.mean():+.2f}" for e in ('18', '19-21', '22-23', '24-26')))
    z = S[S.split == 'test']; print(f'    within vol terciles (test) TDA hi minus lo: ' + ' '.join(f"vol{v} {zz[zz.pct>=2/3].ret.mean()-zz[zz.pct<=1/3].ret.mean():+.2f}" for v, zz in ((1, z[z.vpct <= 1/3]), (2, z[(z.vpct > 1/3) & (z.vpct < 2/3)]), (3, z[z.vpct >= 2/3]))))
    print(f'    vol pct top minus bottom (test, baseline): {z[z.vpct>=2/3].ret.mean()-z[z.vpct<=1/3].ret.mean():+.2f} [t {tcl(z[z.vpct>=2/3], z[z.vpct<=1/3]):+.1f}]')
