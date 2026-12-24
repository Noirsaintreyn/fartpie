"""867c: the books overall (not by sector) by macro regime: large-cap candidates and channel flips; 2019-2026."""
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
R = pd.read_pickle('/home/claude/data867/regimes_sectors.pkl'); FWS = {'QUAD': ['GOLDILOCKS', 'REFLATION', 'STAGFLATION', 'SLOWDOWN'], 'FED': ['HIKING', 'HOLD', 'CUTTING'], 'SLOPE': ['STEEPENING', 'FLATTENING'], 'CREDIT': ['TIGHTENING', 'WIDENING'], 'CURVE': ['NORMAL', 'INVERTED']}
def tag(df, tcol):
    m = pd.to_datetime(df[tcol]).dt.to_period('M').dt.to_timestamp(); return pd.concat([df.reset_index(drop=True), R[list(FWS) + ['SPY']].reindex(m.values).reset_index(drop=True)], axis=1)
F = pd.read_pickle('/home/claude/data772/f782.pkl'); F = tag(F, 'entry'); F['yr'] = pd.to_datetime(F.entry).dt.year
sets = [('large-cap book candidates', F, 'ret', 'yr')]
for book, tf in (('lc', '15m'), ('lc', '1h'), ('sc', '1h'), ('sc', '4h')):
    Z = pickle.load(open(f'/home/claude/data833/r857_{book}_{tf}.pkl', 'rb')); Z = tag(Z, 't'); sets.append((f'{book} {tf} top fifth', Z[Z.top], 'net', 'per'))
r19 = R[R.index.year >= 2019]
print("months 2019-26 per state: " + ' | '.join(f"{fw}: " + ', '.join(f"{s} {(r19[fw] == s).sum()}" for s in st) for fw, st in FWS.items()))
print("SPY monthly 2019-26 per state: " + ' | '.join(f"{fw}: " + ', '.join(f"{s} {r19[r19[fw] == s].SPY.mean():+.1%}" for s in st) for fw, st in FWS.items()))
for nm, D, v, per in sets:
    print(f"\n== {nm} ({len(D):,} trades), mean per trade by regime [periods where it is the best state]")
    for fw, st in FWS.items():
        bp = D.groupby([per, fw])[v].mean().unstack(); best = bp.idxmax(axis=1).value_counts()
        print(f"   {fw:6s} " + ' | '.join(f"{s} {D[D[fw] == s][v].mean():+.2%} (n {(D[fw] == s).sum():,}, best {best.get(s, 0)}/{len(bp)})" for s in st))
