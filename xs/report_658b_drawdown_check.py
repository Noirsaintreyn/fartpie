"""658b: robustness of the 658 D result (declared as a check, no new features): per-era AUC, episode count, coefficient signs, and leave-one-feature-group-out."""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
D = pd.read_pickle(SP + 'd658.pkl'); HAR = ['RV1', 'RV5', 'RV22']; FE = ['B_ALL', 'B_LARGE', 'B_SMALL', 'B_SUB5', 'dB5', 'THRUST', 'SECT_BULL', 'SECT_DISP', 'CORR20', 'AR', 'XDISP', 'B15', 'B1H', 'B4H', 'BD33', 'SPYST', 'QQQST']
Dd = D.dropna(subset=['DD'] + HAR + FE); tr = Dd[Dd.split == 'train']; te = Dd[Dd.split == 'test']
def fit(cols):
    mu, sd = tr[cols].mean(), tr[cols].std(); m = LogisticRegression(max_iter=3000, C=.5).fit((tr[cols] - mu) / sd, tr.DD); return m, mu, sd
def auc(m, mu, sd, cols, z): return roc_auc_score(z.DD, m.predict_proba((z[cols] - mu) / sd)[:, 1]) if z.DD.nunique() > 1 else np.nan
ep = (te.DD.diff() == 1).sum(); print(f'test drawdown episodes (0->1 transitions) {ep}, train {(tr.DD.diff()==1).sum()}')
for nm, cols in (('HAR', HAR), ('HAR+ALL', HAR + FE), ('HAR+breadth only', HAR + ['B_ALL', 'B_LARGE', 'B_SMALL', 'B_SUB5', 'SECT_BULL', 'SECT_DISP']), ('HAR+corr/AR/disp', HAR + ['CORR20', 'AR', 'XDISP']), ('HAR+intraday breadth', HAR + ['B15', 'B1H', 'B4H', 'BD33']), ('HAR+SECT_DISP', HAR + ['SECT_DISP']), ('breadth only (no HAR)', ['B_ALL', 'B_SMALL', 'B_SUB5', 'SECT_BULL', 'SECT_DISP'])):
    m, mu, sd = fit(cols); print(f'  {nm:24s} test AUC {auc(m, mu, sd, cols, te):.3f} | era 18 {auc(m, mu, sd, cols, te[te.era=="18"]):.3f} 22-23 {auc(m, mu, sd, cols, te[te.era=="22-23"]):.3f} 24-26 {auc(m, mu, sd, cols, te[te.era=="24-26"]):.3f} | train {auc(m, mu, sd, cols, tr):.3f}')
m, mu, sd = fit(HAR + FE); print('  coefficients (standardized, + = more drawdown risk): ' + ', '.join(f'{c} {w:+.2f}' for c, w in sorted(zip(HAR + FE, m.coef_[0]), key=lambda x: -abs(x[1]))))
for c in ('B_ALL', 'B_SMALL', 'SECT_DISP', 'SECT_BULL'):
    q = tr[c].quantile([1/3, 2/3]).values; print(f'  {c} terciles P(DD) test low/mid/high: {te[te[c]<=q[0]].DD.mean():.2f} / {te[(te[c]>q[0])&(te[c]<q[1])].DD.mean():.2f} / {te[te[c]>=q[1]].DD.mean():.2f} (train {tr[tr[c]<=q[0]].DD.mean():.2f} / {tr[(tr[c]>q[0])&(tr[c]<q[1])].DD.mean():.2f} / {tr[tr[c]>=q[1]].DD.mean():.2f})')
