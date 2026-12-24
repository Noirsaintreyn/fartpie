"""855b: equal-count comparison. The channel skips late flips without replacing them, so compare each model's top-N with N = BASE top fifth minus its late flips (IDEOLOGY 855)."""
import numpy as np, pandas as pd
LATE = {('lc', '15m'): lambda L: L.NEXT == 'ALIGNED', ('sc', '1h'): lambda L: L.NEXT == 'FAR', ('lc', '1h'): lambda L: L.DAILY != 'ALIGNED', ('sc', '4h'): lambda L: L.DAILY != 'ALIGNED'}
for book, tf in LATE:
    Z = pd.read_pickle(f'/home/claude/data833/r855_{book}_{tf}.pkl'); late = LATE[(book, tf)](Z).values; cost = .0002 if book == 'lc' else .002
    Z['era'] = np.select([Z.t.dt.year <= 2021, Z.t.dt.year <= 2023], ['19-21', '22-23'], '24-26') if book == 'lc' else Z.t.dt.year.astype(str) + np.where(Z.t.dt.month <= 6, 'H1', 'H2')
    Z['per'] = Z.t.dt.year.astype(str) if book == 'lc' else Z.era
    sel = {}
    for era, g in Z.groupby('era'):
        n5 = len(g) // 5; top = g.BASE.rank(ascending=False, method='first') <= n5; keep = top & ~LATE[(book, tf)](g); n = int(keep.sum())
        sel.setdefault('BASE top fifth', []).append(g[top]); sel.setdefault('FILTER (top fifth, late skipped)', []).append(g[keep])
        for k in ('BASE', 'INT', 'MLP'): sel.setdefault(f'{k} same count', []).append(g[g[k].rank(ascending=False, method='first') <= n])
    print(f"\n{book} {tf}")
    ref = None
    for k, parts in sel.items():
        S = pd.concat(parts); bp = S.groupby('per').net.mean(); ref = bp if k.startswith('FILTER') else ref
        line = f"   {k:34s} n {len(S):5,} | flip {S.net.mean():+.2%} C2 {(S.C2 - cost).mean():+.2%} | run {S.run.median():.1%} | {' '.join(f'{p} {v:+.2%}' for p, v in bp.items())}"
        if ref is not None and not k.startswith('FILTER'):
            nb = [p for p in bp.index if p not in ('2018', '2022')]; line += f" | > FILTER {sum(bp[p] > ref.get(p, -9) for p in nb)}/{len(nb)}"
        print(line)
