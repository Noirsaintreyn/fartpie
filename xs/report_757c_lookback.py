"""757c: learner lift (top 20% minus rest) by macro intensity. Descriptive."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import online, naive
from report_713b_greeks_only import trailing_cut
from report_705_online_learner import FW
from report_757_macro_intensity import prior
M4 = ['RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK']
L = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); L['t'] = naive(L.t); L['exit'] = naive(L.exit)
ev = L.sort_values('exit')[['exit', 'tk', 'y']].values; sw, sn, pr = {}, {}, {}; gw = gn = 0.0; p = 0
for d, g in L.groupby('t'):
    while p < len(ev) and ev[p][0] < d: sw[ev[p][1]] = sw.get(ev[p][1], 0.0) + ev[p][2]; sn[ev[p][1]] = sn.get(ev[p][1], 0.0) + 1; gw += ev[p][2]; gn += 1; p += 1
    b = gw / gn if gn else 0.3
    for ix, tk in zip(g.index, g.tk): pr[ix] = (sw.get(tk, 0.0) + 20 * b) / (sn.get(tk, 0.0) + 20)
L['PRATE'] = pd.Series(pr); L['POOL'] = online(L, 't', FW + ['PRATE']); L['p80'] = trailing_cut(L.t.values, L.POOL.values, 365, .8)
S = L[L.POOL.notna() & L.p80.notna()].reset_index(drop=True); R = pd.read_pickle(SP + 'r757.pkl')['R']
S = pd.concat([S, prior(R[M4 + ['INT']], S.t.values)], axis=1); S['TOP'] = S.POOL >= S.p80; yr = S.t.dt.year
def lift(m):
    a, b = S[m & S.TOP].net, S[m & ~S.TOP].net; return f"top {a.mean():+.2%} vs rest {b.mean():+.2%} = lift {a.mean() - b.mean():+.2%} (n {len(a)}/{len(b)})"
print(f"757c: {len(S)} scored S&P daily flips; overall " + lift(S.INT.notna()))
print('  by INTENSITY:')
for k in range(5): print(f"   {k}/4: " + lift(S.INT == k))
print('  by measure (adverse | benign):')
for m in M4: print(f"   {m:8s} " + lift(S[m] == 1) + ' | ' + lift(S[m] == 0))
print('  lift by era x intensity (0-1 / 2 / 3-4):')
for en, a, b in [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]:
    e = (yr >= a) & (yr <= b); cells = []
    for nm, mk in (('0-1', S.INT <= 1), ('2', S.INT == 2), ('3-4', S.INT >= 3)):
        x, y_ = S[e & mk & S.TOP].net, S[e & mk & ~S.TOP].net; cells.append(f"{nm}: {x.mean() - y_.mean():+.2%} (n {len(x)})")
    print(f"   {en}: " + ' | '.join(cells))
S.to_pickle(SP + 's757c.pkl')
print('\n  757c addendum: top 20% / rest / lift by era under GROWTH slowing and ENERGY-INFLATION risk (adverse | benign)')
for nm, adv in (('GROWTH slowing', S.GROWTH == 1), ('INFLRISK on', S.INFLRISK == 1), ('BOTH on', (S.GROWTH == 1) & (S.INFLRISK == 1))):
    ben = (S.GROWTH == 0) & (S.INFLRISK == 0) if nm == 'BOTH on' else ~adv & S[nm.split()[0] if nm != 'INFLRISK on' else 'INFLRISK'].notna()
    print(f"   {nm}:")
    for en, a, b in [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]:
        e = (yr >= a) & (yr <= b); cells = []
        for tag, mk in (('adverse', adv), ('benign' if nm != 'BOTH on' else 'neither', ben)):
            x, y_ = S[e & mk & S.TOP].net, S[e & mk & ~S.TOP].net
            cells.append(f"{tag} top {x.mean():+.1%} rest {y_.mean():+.1%} lift {x.mean() - y_.mean():+.1%} (n {len(x)})")
        print(f"     {en}: " + ' | '.join(cells))
