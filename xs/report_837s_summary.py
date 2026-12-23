"""837 A-C summary: every model / window vs the live 12m ridge, per book."""
import pickle, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import spearmanr
def boot(Z, col, n=400, seed=1):
    rng = np.random.default_rng(seed); ms = Z.m.unique(); g = {m: Z.index[Z.m == m].values for m in ms}; w = 0
    for _ in range(n):
        s = Z.loc[np.concatenate([g[m] for m in rng.choice(ms, len(ms))])]; w += spearmanr(s[col], s.run)[0] > spearmanr(s.R12, s.run)[0]
    return w / n
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    try: L, P = pickle.load(open(f'/home/claude/data833/r837_{book}_{tf}.pkl', 'rb'))
    except Exception: print(book, tf, 'missing'); continue
    Z = L.copy()
    for k, v in P.items(): Z[k] = v
    Z['BLEND'] = Z.R12.rank(pct=True) + Z.HYB12.rank(pct=True)
    cols = ['R6', 'R12', 'R24', 'MLP6', 'MLP12', 'MLP24', 'HYB6', 'HYB12', 'HYB24', 'HCLS12', 'LOG12', 'BLEND']
    Z = Z.dropna(subset=cols).reset_index(drop=True); Z['m'] = Z.t.dt.to_period('M')
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['big'] = Z.groupby('era').run.transform(lambda s: s >= s.quantile(.9))
    print(f"\n{book} {tf}: {len(Z):,} flips scored by every model ({Z.t.min():%Y-%m} ->)")
    r0 = {e: spearmanr(g.R12, g.run)[0] for e, g in Z.groupby('era') if len(g) >= 30}
    for c in cols:
        q = Z.groupby('era')[c].transform(lambda s: pd.qcut(s.rank(method='first'), 5, labels=False) + 1); top = Z[q == 5]
        er = {e: spearmanr(g[c], g.run)[0] for e, g in Z.groupby('era') if len(g) >= 30}; allb = all(er[e] > r0[e] for e in er) if c != 'R12' else None
        ex = f"+2% {(top.run >= .02).mean():.0%}" if book == 'lc' else f"+30% {(top.run >= .3).mean():.0%} +100% {(top.run >= 1).mean():.0%}"
        print(f"   {c:7s} rho {spearmanr(Z[c], Z.run)[0]:+.3f} [{' '.join(f'{e} {v:+.2f}' for e, v in er.items())}]{'' if allb is None else (' ALL ERAS' if allb else '')} | catch {Z[Z.big].index.isin(top.index).mean():.0%}"
              f" | top-fifth median {top.run.median():.1%} {ex}" + ('' if c == 'R12' else f" | P(better than R12) {boot(Z, c):.0%}"))
