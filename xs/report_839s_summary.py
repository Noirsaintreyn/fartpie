"""839 summary: base vs + indicator inputs."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
def boot(Z, col, ref, n=400, seed=1):
    rng = np.random.default_rng(seed); ms = Z.m.unique(); g = {m: Z.index[Z.m == m].values for m in ms}; w = 0
    for _ in range(n):
        s = Z.loc[np.concatenate([g[m] for m in rng.choice(ms, len(ms))])]; w += spearmanr(s[col], s.run)[0] > spearmanr(s[ref], s.run)[0]
    return w / n
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    L, P = pickle.load(open(f'/home/claude/data833/r839_{book}_{tf}.pkl', 'rb')); Z = L.copy()
    for k, v in P.items(): Z[k] = v
    Z = Z.dropna(subset=list(P)).reset_index(drop=True); Z['m'] = Z.t.dt.to_period('M'); live = 'HYB24' if book == 'lc' else 'R12'
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['big'] = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9)); r0 = {e: spearmanr(g[live], g.run)[0] for e, g in Z.groupby('era') if len(g) >= 30}
    print(f"\n{book} {tf}: {len(Z):,} flips (live model {live})")
    for c in ('R12', 'R12N', 'HYB24', 'HYB24N'):
        q = Z.groupby('era')[c].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); top = Z[q == 5]
        er = {e: spearmanr(g[c], g.run)[0] for e, g in Z.groupby('era') if len(g) >= 30}; allb = c != live and all(er[e] > r0[e] for e in er)
        ex = f"+2% {(top.run >= .02).mean():.0%}" if book == 'lc' else f"+30% {(top.run >= .3).mean():.0%} +100% {(top.run >= 1).mean():.0%}"
        print(f"   {c:7s}{' (live)' if c == live else '       '} rho {spearmanr(Z[c], Z.run)[0]:+.3f} [{' '.join(f'{e} {v:+.2f}' for e, v in er.items())}]{' ALL ERAS' if allb else ''} | catch {Z[Z.big].index.isin(top.index).mean():.0%}"
              f" | top-fifth median {top.run.median():.1%} {ex}" + ('' if c == live else f" | P(better than live) {boot(Z, c, live):.0%}"))
