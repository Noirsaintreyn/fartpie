"""983d evaluation: Brier of the HAR vol model vs leave-one-leg-out base rates; by era; calibration; leg-clustered bootstrap."""
import sys, numpy as np, pandas as pd
R = pd.read_pickle(sys.argv[1] if len(sys.argv) > 1 else '/home/claude/fartpie/xs/s983d.pkl'); PCOL = sys.argv[2] if len(sys.argv) > 2 else 'p'
LEV = ['0.5', '1', '1.5', '2', '3']
L = pd.concat([pd.DataFrame(dict(leg=R.leg, t=R.t, sym=R.sym, wk=R.wk, dbear=R.dbear, lev=x, p=R[f'{PCOL}{x}'], y=R[f'y{x}'].astype(float))) for x in LEV], ignore_index=True)
g = L.groupby(['lev']).y.agg(['sum', 'count']); gl = L.groupby(['lev', 'leg']).y.agg(['sum', 'count'])
L = L.join(g, on='lev').join(gl, on=['lev', 'leg'], rsuffix='_leg'); L['base'] = (L['sum'] - L['sum_leg']) / (L['count'] - L['count_leg'])
L['era'] = pd.cut(L.t.dt.year, [1900, 1989, 1999, 2009, 2019, 2030], labels=['1974-89', '1990-99', '2000-09', '2010-19', '2020+'])
L['bm'] = (L.p - L.y) ** 2; L['bb'] = (L.base - L.y) ** 2
print(f"983d evaluation ({PCOL}): {R.leg.nunique()} legs, {len(R)} bear-week states, {len(L)} state-levels")
print(f"  overall Brier: vol model {L.bm.mean():.4f} vs base rate {L.bb.mean():.4f}  (skill vs base {1 - L.bm.mean() / L.bb.mean():+.1%})")
legs = L.leg.unique(); rng = np.random.default_rng(1); G = L.groupby('leg')[['bm', 'bb']].sum(); Nn = L.groupby('leg').size()
bs = []
for _ in range(2000):
    s = rng.choice(legs, len(legs)); bs.append((G.loc[s, 'bb'].sum() - G.loc[s, 'bm'].sum()) / Nn.loc[s].sum())
bs = np.array(bs); print(f"  Brier improvement (base - model), leg-clustered 95% CI: {np.percentile(bs, 2.5):+.4f} to {np.percentile(bs, 97.5):+.4f}; share of resamples model better {(bs > 0).mean():.0%}")
print("  by era (legs, model Brier, base Brier, model better?):")
wins = 0
for e, q in L.groupby('era', observed=True):
    w = q.bm.mean() < q.bb.mean(); wins += w; print(f"    {e}: legs {q.leg.nunique():3d}, states {len(q) // 5:4d}  model {q.bm.mean():.4f}  base {q.bb.mean():.4f}  {'YES' if w else 'no'}")
print(f"  eras won: {wins} of {L.era.nunique()}")
print("  by level (mean predicted, realized, model Brier, base Brier):")
for lv, q in L.groupby('lev'): print(f"    {lv} ATR: predicted {q.p.mean():.0%}, realized {q.y.mean():.0%}, model {q.bm.mean():.4f}, base {q.bb.mean():.4f}")
print("  calibration (bins of model probability: n, mean predicted, realized):")
L['bin'] = pd.cut(L.p, np.arange(0, 1.01, .1), include_lowest=True); ok = True
for bn, q in L.groupby('bin', observed=True):
    dev = q.y.mean() - q.p.mean(); flag = len(q) >= 100 and abs(dev) > .10; ok &= not flag
    print(f"    {bn}: n {len(q):4d}  predicted {q.p.mean():.0%}  realized {q.y.mean():.0%}  ({dev:+.0%}){'  <-- off >10 pts' if flag else ''}")
print(f"  calibration within +-10 pts in every bin with >=100: {'YES' if ok else 'NO'}")
S = L[(L.wk == 6) & L.dbear]
if len(S): print(f"  week-6 daily-bear states (like now): {S.leg.nunique()} legs; by level predicted vs realized: " + ' ; '.join(f"{lv} {q.p.mean():.0%}/{q.y.mean():.0%}" for lv, q in S.groupby('lev')))
print(f"PASS: {'YES' if (L.bm.mean() < L.bb.mean() and wins >= 3 and ok) else 'NO'}")
