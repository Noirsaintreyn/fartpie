"""Report 633 (Dec 3 2026, Rey: 'pcv or volatility skew mostly works during pullbacks, can't we make an advanced zscore with it'). DECLARED BEFORE RESULTS.
Hypothesis: put/call volume and skew carry information about vector-flip returns mainly when the name is in a pullback (hedging/fear is extreme, flips are bounces); outside pullbacks they are noise. Mechanism: capitulation hedging demand pushes dealers/price to an extreme that mean-reverts.
Definitions (all prior-close): PB = 20d drawdown (prior close / 20d high - 1) in the deepest third of TRAIN (2019-21) flips of that book (non-PB = rest). zPCV, zSKEW = trailing 252d z of theta pc_vol, skew (PIT, shift 1, min 60). HI = z > +0.5, LO = z < -0.5 (fixed, not fitted), MID otherwise.
Step 1 (no fitting): for each book, mean bp of HI vs LO for zPCV and zSKEW separately within PB and within non-PB, by era, month-clustered t of HI-LO. Prediction: |effect| larger inside PB, same sign in every era.
Step 2 (the 'advanced z-score'): ZADV = s1*zPCV + s2*zSKEW (equal weights, clipped +-3), signs s fixed from the TRAIN PB subset only (sign of the HI-LO difference), then judged on TEST (2018 + 2022+): mean by ZADV tercile (cuts from train PB) inside PB and non-PB, by era, month-clustered t top-bottom, Spearman by era.
Books: LARGE-15m, LARGE-1h (wide_T, S&P ratio>=1.5, 23 theta names), LARGE-1D (t626 1D trades on theta names, 3bp). In-sample caveats as 629. PASS = test top-bottom within PB same sign as train and in each test era, |t|>=2, and clearly larger than non-PB."""
import sys, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
exec(open('xs/report_629_all_leads_all_books.py').read().split('ALL = {}')[0])
from scipy.stats import spearmanr
ZS = []
for tk in THETA:
    X = pd.read_csv(UP + f'data/theta_feat2/{tk}.csv', parse_dates=['date']).set_index('date').sort_index(); z = lambda s: ((s - s.rolling(252, min_periods=60).mean()) / s.rolling(252, min_periods=60).std()).shift(1).clip(-3, 3)
    ZS.append(pd.DataFrame({'tk': tk, 'day': X.index, 'zpcv': z(X['pc_vol']).values, 'zsk': z(X['skew']).values}))
ZS = pd.concat(ZS)
def addpb(D):
    out = []
    for tk, g in D.groupby('tk'):
        c = R.daily_large(tk)['close'].dropna(); dd = (c / c.rolling(20).max() - 1).shift(1); g = g.copy(); g['dd'] = dd.reindex(g.day, method='ffill').values; out.append(g)
    D = pd.concat(out).merge(ZS, on=['tk', 'day'], how='left'); return D.dropna(subset=['zpcv', 'zsk', 'dd'])
def tcl(A, B):
    dd = pd.concat([A.assign(s=1), B.assign(s=-1)]); g = dd.groupby('mon').apply(lambda x: pd.Series(dict(n1=(x.s == 1).sum(), n0=(x.s == -1).sum(), s1=x.y[x.s == 1].sum(), s0=x.y[x.s == -1].sum()))); m1, m0 = A.y.mean(), B.y.mean()
    se = np.sqrt((((g.s1 - g.n1 * m1) / len(A) - (g.s0 - g.n0 * m0) / len(B)) ** 2).sum()); return (m1 - m0) / se if se > 0 and len(A) > 5 and len(B) > 5 else np.nan
ERAS = ['18', '19-21', '22-23', '24-26']
def run(D, name, unit):
    sc = 1e4 if unit == 'bp' else 100; D = addpb(D); y = D.t.dt.year; D['era'] = np.select([y <= 2018, y <= 2021, y <= 2023], ERAS[:3], ERAS[3]); D['mon'] = D.t.dt.to_period('M'); tr = D.era == '19-21'; te = ~tr
    cut = D[tr].dd.quantile(1 / 3); D['PB'] = D.dd <= cut; print(f'\n##### {name}: n {len(D)} (train {int(tr.sum())}), base {D.y.mean()*sc:+.1f}{unit}; PB cut dd<={cut*100:.1f}% (PB share {D.PB.mean()*100:.0f}%)')
    sg = {}
    print('STEP 1 HI-LO difference (bp/pp) [t] by era; cell n in brackets')
    for f, lab in (('zpcv', 'PCV'), ('zsk', 'SKEW')):
        for pb in (True, False):
            S = D[D.PB == pb]; hi = S[f] > .5; lo = S[f] < -.5; s = f'  {lab:5s} {"PB    " if pb else "nonPB "}'
            for e in ERAS:
                m = S.era == e; A = S[hi & m]; B = S[lo & m]; s += f' | {e}: ' + (f'{(A.y.mean()-B.y.mean())*sc:+6.1f} [{tcl(A, B):+4.1f}] ({len(A)}/{len(B)})' if len(A) >= 15 and len(B) >= 15 else '     --        ')
            A = S[hi & te]; B = S[lo & te]; s += f' || TEST {(A.y.mean()-B.y.mean())*sc:+6.1f} [{tcl(A, B):+4.1f}]'; print(s)
        S = D[D.PB & tr]; sg[f] = np.sign(S[S[f] > .5].y.mean() - S[S[f] < -.5].y.mean())
    print(f'  train-PB signs: PCV {sg["zpcv"]:+.0f} SKEW {sg["zsk"]:+.0f}'); D['Z'] = (sg['zpcv'] * D.zpcv + sg['zsk'] * D.zsk) / 2
    q1, q2 = D[tr & D.PB].Z.quantile([1 / 3, 2 / 3]); D['ZT'] = np.where(D.Z <= q1, 1, np.where(D.Z <= q2, 2, 3))
    print('STEP 2 ZADV terciles (cuts from train PB): mean by tercile; top-bottom [t]; Spearman')
    for pb in (True, False):
        for lab, m in (('TRAIN', tr), ('TEST', te)):
            S = D[(D.PB == pb) & m]; A = S[S.ZT == 3]; B = S[S.ZT == 1]
            print(f'  {"PB    " if pb else "nonPB "}{lab:5s} T1 {S[S.ZT==1].y.mean()*sc:+7.1f} T2 {S[S.ZT==2].y.mean()*sc:+7.1f} T3 {S[S.ZT==3].y.mean()*sc:+7.1f} (n {len(S[S.ZT==1])}/{len(S[S.ZT==2])}/{len(S[S.ZT==3])})  top-bottom {(A.y.mean()-B.y.mean())*sc:+7.1f} [{tcl(A, B):+4.1f}]  rho {spearmanr(S.Z, S.y)[0]:+.3f}')
        s = f'    {"PB   " if pb else "nonPB"} by era top-bottom: '
        for e in ERAS:
            S = D[(D.PB == pb) & (D.era == e)]; A = S[S.ZT == 3]; B = S[S.ZT == 1]; s += f'{e} ' + (f'{(A.y.mean()-B.y.mean())*sc:+6.1f} ({len(A)}/{len(B)})' if len(A) >= 15 and len(B) >= 15 else '   --') + ' | '
        print(s)
Wt = pd.read_parquet(UP + 'xs/ext/wide_T.parquet'); Wt = Wt[Wt.sp & (Wt.ratio >= 1.5) & Wt.tk.isin(THETA)].copy(); Wt['t'] = pd.to_datetime(Wt.entry); Wt['y'] = Wt.ret; Wt['day'] = Wt.t.dt.normalize()
for tf, h in (('LARGE-15m', False), ('LARGE-1h', True)): run(Wt[Wt.h1 == h][['tk', 't', 'day', 'y']], tf, 'bp')
T = pd.read_pickle(SC + 't626.pkl'); T['y'] = T.gross - .0003; T = T[(T.t < '2026-03-20') & (T.tf == '1D') & T.tk.isin(THETA)].copy(); T['day'] = T.t.dt.normalize(); run(T[['tk', 't', 'day', 'y']], 'LARGE-1D', 'pp')
