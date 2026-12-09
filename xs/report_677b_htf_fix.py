"""Report 677 bug fix: HTF was stored as the raw higher-timeframe regime (-1/+1) instead of on/off (1 = bull). Recompute every row from the saved flips
(e677d / e677h pickles, identical to a rerun with the fixed line) and print the full tables again."""
import numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore')
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
exec(open('xs/report_677_ict_pairings.py').read().split('# ================================================================ PRIMARY')[0].split("SP = ")[0])
exec('\n'.join(l for l in open('xs/report_677_ict_pairings.py').read().split('# ================================================================ PRIMARY')[0].split('\n') if l.startswith(('ERAS', 'K, W', 'def ', '    ', 'CON'))))
D = pd.read_pickle(SP + 'e677d.pkl'); H = pd.read_pickle(SP + 'e677h.pkl')
for X in (D, H): X['HTF'] = np.where(X.HTF.isna(), np.nan, (X.HTF == 1).astype(float)); add_mixes(X)
print(f'DAILY: {len(D)} flips; HTF ON {D.HTF.mean():.0%}')
for setn, Z in (('ALL', D), ('HV', D[D.hv])):
    print(f'\n=== DAILY {setn} (fixed): concept ON minus OFF, mean R')
    for c in CON:
        tr = cl_diff(Z[Z.split == 'train'], c); te = cl_diff(Z[Z.split == 'test'], c)
        er = [cl_diff(Z[f(Z.y)], c)[0] for _, f in ERAS]; same = sum(np.sign(e) == np.sign(te[0]) for e in er if e == e)
        ok = tr[0] == tr[0] and te[0] == te[0] and np.sign(tr[0]) == np.sign(te[0]) and abs(te[1]) >= 3 and same >= 3; on = Z[Z[c] == 1]
        print(f"  {c:16s} ON {Z[c].mean():4.0%} | train {tr[0]:+.2f} [t {tr[1]:+.1f}] n {tr[2]}/{tr[3]} | test {te[0]:+.2f} [t {te[1]:+.1f}] n {te[2]}/{te[3]} | eras " + ' '.join(f'{e:+.2f}' for e in er) +
              f" | ON win {np.mean(on.net > 0):.0%} mean R {on.R.mean():+.2f} | PASS={ok}")
print(f'\n1H (fixed): {len(H)} flips; HTF ON {H.HTF.mean():.0%}')
for c in CON + ['KZ']:
    a = cl_diff(H, c, cl='day'); yrs = [cl_diff(H[H.y == y], c, cl='day')[0] for y in sorted(H.y.unique())]; on = H[H[c] == 1]
    print(f"  {c:16s} ON {H[c].mean():4.0%} | all {a[0]:+.2f} [t {a[1]:+.1f}] n {a[2]}/{a[3]} | by year " + ' '.join(f'{y}:{v:+.2f}' for y, v in zip(sorted(H.y.unique()), yrs)) + f" | ON win {np.mean(on.net > 0):.0%} mean R {on.R.mean():+.2f}")
