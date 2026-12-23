"""830: the daily run model trained on all sub-$5 flips, scored on sub-$1 flips (IDEOLOGY 830)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from scipy.stats import spearmanr
src = open('xs/report_829_bigflip_daily.py').read(); exec(src[:src.index("ER = (")])
F = pd.read_pickle('/home/claude/data808/flips_all_sc.pkl'); F = F[(F.px < 5) & F.exit.notna()].reset_index(drop=True)
D7 = pd.read_pickle('/home/claude/data772/daily.pkl'); FR = pd.read_pickle('/home/claude/data808/fresh809.pkl'); ALL = {**D7, **FR}
def bars(tk):
    z = ALL.get(tk)
    if z is None: return None
    z = z.rename(columns=str.lower)[['open', 'high', 'low', 'close', 'volume']]; z.index = pd.to_datetime(z.index).tz_localize(None) if getattr(z.index, 'tz', None) else pd.to_datetime(z.index); return z
F = build(F, bars); F['P'] = m0(F, 150)
print(f"all sub-$5 daily flips {len(F):,} ({F.tk.nunique()} names); with a forecast {F.P.notna().sum():,}")
for lab, m in (('sub-$1', F.px < 1), ('sub-$1, $vol >= 250k', (F.px < 1) & (F.dv >= 2.5e5)), ('$1-5', F.px >= 1)):
    Z = F[m].dropna(subset=['P', 'RUN']).copy()
    if len(Z) < 25: print(f"  {lab}: only {len(Z)} scored"); continue
    Z['big'] = Z.groupby(Z.t.dt.year).RUN.transform(lambda s: s >= s.quantile(.9)); Z['q'] = pd.qcut(Z.P.rank(method='first'), 5, labels=False) + 1
    rho, p = spearmanr(Z.P, Z.RUN)
    print(f"  {lab:22s} n {len(Z):4d} | rho {rho:+.2f} (p {p:.3f}) | top-10% runs in the top fifth {Z[Z.big].q.eq(5).mean():.0%} (n big {Z.big.sum()}) | median run by fifth "
          + ' / '.join(f"{g.RUN.median():.0%}" for _, g in Z.groupby('q')) + ' | mean trade ret by fifth ' + ' / '.join(f"{g.ret.mean():+.0%}" for _, g in Z.groupby('q'))
          + f" | runs >= +100%: top fifth {(Z[Z.q == 5].RUN >= 1).mean():.0%} vs bottom {(Z[Z.q == 1].RUN >= 1).mean():.0%}")
