import itertools, numpy as np, pandas as pd, sys
exec(open('xasset924.py').read().split("rows = []")[0])     # reuse the loaders / weekly states from 924c
ev = [d for d, o in OUT.items() if o != 'NOW']; fl_true = [OUT[d] == 'FLUSH' for d in ev]
def b(name, d):
    s = state(name, d); return np.nan if s.strip() == 'n/a' else float(s.startswith('BULL'))
V = {}
for k in WK: V[k + ' bull'] = [b(k, d) for d in ev]
V['bills rising (26w)'] = [float(chg(IRX, d) > 0) for d in ev]; V['curve < 0.5'] = [float((TNX[TNX.index <= d].iloc[-1] - IRX[IRX.index <= d].iloc[-1]) < .5) for d in ev]
V['VIX > 30'] = [np.nan if d.year < 1990 else float(VIX[VIX.index <= d].iloc[-1] > 30) for d in ev]
for k in list(V): V['NOT ' + k] = [np.nan if np.isnan(x) else 1 - x for x in V[k]]
M = pd.DataFrame(V, index=[d.date() for d in ev]); print(f"{M.shape[1]} candidate reads (each market, both directions) x {len(ev)} completed flips, 3 flushes")
def n_sep(lab):
    lab = np.array(lab); c = 0; names = []
    for k in M:
        x = M[k].values; f = x[lab & ~np.isnan(x)]; g = x[~lab & ~np.isnan(x)]
        if len(f) >= 2 and len(g) >= 4 and f.mean() >= 2 / 3 and g.mean() <= 2 / 9 + 1e-9: c += 1; names.append(k)
    return c, names
obs, names = n_sep(fl_true); print(f"TRUE labels: {obs} reads separate (on in >= 2/3 of flushes, <= 2/9 of fakes): {names}")
cnt = []
for comb in itertools.combinations(range(len(ev)), 3):
    lab = [i in comb for i in range(len(ev))]; cnt.append(n_sep(lab)[0])
cnt = np.array(cnt)
print(f"all {len(cnt)} ways to pick 3 'flushes' out of 12 at random: median {np.median(cnt):.0f} separating reads, share with >= 1: {(cnt >= 1).mean():.0%}, >= {obs}: {(cnt >= obs).mean():.1%}")
