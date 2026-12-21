import json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
B = pd.read_pickle('/home/claude/data772/r777.pkl')['B']; S = json.load(open('/home/claude/wt_main/sp500_sectors.json')); nm = [t for t in S if t in B.columns]; B = B[nm]
spy = pd.read_pickle('/home/claude/data805/px805.pkl')['SPY']; c = (spy['close'] if 'close' in spy else spy['Close']).astype(float); c = c[c.index >= '2016-01-01']
BR = B.mean(axis=1).where(B.notna().sum(axis=1) >= 300); SD = pd.DataFrame({s: B[[t for t in nm if S[t] == s]].mean(axis=1) for s in sorted(set(S.values()))}).std(axis=1, ddof=1)
DD = (pd.concat([c.shift(-k) for k in range(1, 21)], axis=1).min(axis=1) / c - 1 <= -0.05).astype(float); DD[c.shift(-20).isna()] = np.nan
f20 = c.shift(-20) / c - 1
D = pd.DataFrame(dict(BR=BR, SD=SD)).join(DD.rename('DD'), how='inner').join(f20.rename('f20')).dropna(); y = D.index.year
D['era'] = np.select([y <= 2017, y == 2018, y <= 2021, y <= 2023], ['16-17', '2018', '19-21', '22-23'], '24-26'); D['split'] = np.where(D.era == '19-21', 'train', np.where(D.era == '16-17', 'pre', 'test'))
tr = D[D.split == 'train']; T = lambda col: tr[col].quantile([1 / 3, 2 / 3]).values
def lab(col): q = T(col); return pd.Series(np.where(D[col] <= q[0], 'low', np.where(D[col] >= q[1], 'high', 'mid')), index=D.index)
D['sdt'], D['brt'] = lab('SD'), lab('BR')
print('(1) drop episodes (first day of a run of DD=1 days; SPY then fell 5%+ within 20 sessions):')
st = D.index[(D.DD == 1) & (D.DD.shift(1) != 1)]
for e in ('2018', '19-21', '22-23', '24-26'):
    ss = [d for d in st if D.era[d] == e]
    if not ss: continue
    cnt = pd.Series([D.sdt[d] for d in ss]).value_counts().reindex(['low', 'mid', 'high']).fillna(0).astype(int)
    pre = pd.Series([D.sdt[D.index[max(0, D.index.get_loc(d) - 20):D.index.get_loc(d)]].eq('high').mean() for d in ss])
    print(f"  {e}: {len(ss)} episodes; SD at start low/mid/high {cnt['low']}/{cnt['mid']}/{cnt['high']}; share of the prior 20 days split (high SD) {pre.mean():.0%}")
    print('    ' + ', '.join(f"{d:%Y-%m-%d}({D.sdt[d][0].upper()})" for d in ss))
print('\n(2) SPY next 20 sessions by tercile (2019-21 cuts): mean / % up / worst tenth')
for col in ('sdt', 'brt'):
    print(f"  {'SECTOR DISAGREEMENT' if col == 'sdt' else 'BREADTH'}")
    res = {}
    for g, m in [('ALL', D.index == D.index), ('train', D.split == 'train'), ('test', D.split == 'test')] + [(e, D.era == e) for e in ('16-17', '2018', '19-21', '22-23', '24-26')]:
        r = {k: D[m & (D[col] == k)].f20 for k in ('low', 'mid', 'high')}; res[g] = r
        print(f"    {g:6s} " + ' | '.join(f"{k} {r[k].mean():+.2%} {(r[k] > 0).mean():.0%} {r[k].quantile(.1) if len(r[k]) else np.nan:+.1%} (n {len(r[k])})" for k in ('low', 'mid', 'high')))
    for stat, fn in (('mean', lambda s: s.mean()), ('%up', lambda s: (s > 0).mean()), ('worst10', lambda s: s.quantile(.1))):
        sg = lambda g: np.sign(fn(res[g]['low']) - fn(res[g]['high'])) if len(res[g]['low']) and len(res[g]['high']) else 0
        ref = sg('ALL'); te = [e for e in ('2018', '22-23', '24-26') if sg(e) == ref]
        print(f"    rule {stat:7s}: low-minus-high sign ALL {ref:+.0f}, train {sg('train'):+.0f}, test {sg('test'):+.0f}, test eras same {te} -> {'PASS' if ref and sg('train') == ref and sg('test') == ref and len(te) >= 2 else 'fail'}")
