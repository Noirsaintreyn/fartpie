"""694 (descriptive, Rey: "do trades taken after these have a higher win rate"): win rate (net > 0) and average win / loss in R for the kept leads, panel train | test and holdout.
Flags and cuts exactly as 687/690/691/692 (frozen). No new hypothesis; LPM month-clustered t."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import cl, SP
Z = pd.read_pickle(SP + 'e692.pkl').merge(pd.read_pickle(SP + 'e691.pkl')[['tk', 't', 'F_VOL', 'atrp']], on=['tk', 't'], how='left')
H = pd.read_pickle(SP + 'e692h.pkl')
for D in (Z, H): D['WIN'] = (D.net > 0).astype(float)
tr = Z.y.between(2019, 2021); scut = Z[tr].PUSH_Z.quantile(2 / 3); S = Z[tr & (Z.PUSH_Z >= scut)]; g_lo, g_hi = S.GAPSHARE.quantile([1 / 3, 2 / 3]).values
r_lo, r_hi = Z[tr].RISK.quantile([1 / 3, 2 / 3]).values; a_lo, a_hi = Z[tr].atrp.quantile([1 / 3, 2 / 3]).values
def flags(D):
    st = D.PUSH_Z >= scut
    f = {'Gap-built strong push (vs bottom-third gap share, strong)': np.where(st & (D.GAPSHARE >= g_hi), 1.0, np.where(st & (D.GAPSHARE <= g_lo), 0.0, np.nan)),
         'Gap-built strong push (vs all other flips)': np.where(st & (D.GAPSHARE >= g_hi), 1.0, 0.0),
         'Earnings gap-up in 5d (vs no report)': np.where(D.E_UP == 1, 1.0, np.where(D.NONE == 1, 0.0, np.nan)),
         'Earnings gap-down in 5d (vs no report)': np.where(D.E_DN == 1, 1.0, np.where(D.NONE == 1, 0.0, np.nan))}
    if 'F_VOL' in D:
        f['Push volume top third (daily)'] = D.F_VOL.values; f['Sweep + displacement'] = D.F_SD.values
        f['Wide stop (top vs bottom third)'] = np.where(D.RISK >= r_hi, 1.0, np.where(D.RISK <= r_lo, 0.0, np.nan))
        f['High ATRP (top vs bottom third)'] = np.where(D.atrp >= a_hi, 1.0, np.where(D.atrp <= a_lo, 0.0, np.nan))
    return f
def line(D, ind, lab):
    ind = pd.Series(ind, index=D.index); A, B = D[ind == 1], D[ind == 0]; d = cl(D, ind, 'WIN')
    aw = lambda s: s[s.net > 0].R.mean(); al = lambda s: s[s.net <= 0].R.mean()
    return f"{lab}: win {A.WIN.mean():.1%} vs {B.WIN.mean():.1%} (diff {100 * d[0]:+.1f} pts [t {d[1]:+.1f}]) | avg win {aw(A):+.2f} vs {aw(B):+.2f}R | avg loss {al(A):+.2f} vs {al(B):+.2f}R | mean {A.R.mean():+.2f} vs {B.R.mean():+.2f}R | n {len(A)}/{len(B)}"
print(f"694: panel {len(Z)} flips, win rate {Z.WIN.mean():.1%} (train {Z[tr].WIN.mean():.1%}, test {Z[~tr].WIN.mean():.1%}); holdout {len(H)} flips, win {H.WIN.mean():.1%}")
FZ, FH = flags(Z), flags(H)
for k in FZ:
    print('\n' + k)
    print('  panel all   ' + line(Z, FZ[k], ''))
    print('  train 19-21 ' + line(Z[tr], pd.Series(FZ[k], index=Z.index)[tr], ''))
    print('  test        ' + line(Z[~tr], pd.Series(FZ[k], index=Z.index)[~tr], ''))
    if k in FH: print('  holdout     ' + line(H, FH[k], ''))
