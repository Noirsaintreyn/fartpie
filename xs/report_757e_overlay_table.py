"""757e: static overlay tables for the morning report (from 757b / 757c / 757d data): every combination of the 4 macro measures, grade, intensity."""
import sys, json, itertools, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean
from report_713_dealer_learner import naive
from report_757_macro_intensity import prior
M4 = ['RATEVOL', 'DISCOUNT', 'GROWTH', 'INFLRISK']
R = pd.read_pickle(SP + 'r757.pkl')['R']; RAW = pd.read_pickle(SP + 'daily660.pkl')
spy = clean(RAW['SPY']).close; spy.index = naive(spy.index).normalize(); spy = spy[~spy.index.duplicated()]
F = pd.DataFrame({h: spy.shift(-h) / spy - 1 for h in (21, 63)}, index=spy.index); Dd = R.join(F).loc['2009-01-01':].dropna(subset=['INT'])
T = pd.read_pickle(SP + 't713A.pkl')['T']; S = T[T.entry >= '2019-08-13'].reset_index(drop=True); S = pd.concat([S, prior(R[M4 + ['INT']], S.entry.values)], axis=1)
H = pd.read_pickle(SP + 's757c.pkl'); H = H[H.TOP]
out = dict(combo={}, intensity={}, note='757b-e: SPY forward days 2009+, live large-cap candidates 2019-08+, high-prob top-20% picks 2018+')
def cell(m_d, m_s, m_h):
    z = Dd[m_d]; s = S[m_s].ret; h = H[m_h].net
    return dict(days=int(m_d.sum()), spy21=round(float(z[21].mean()) * 100, 2) if len(z) else None, up21=round(float((z[21] > 0).mean()) * 100) if len(z) else None,
                spy63=round(float(z[63].mean()) * 100, 2) if len(z) else None, up63=round(float((z[63] > 0).mean()) * 100) if len(z) else None,
                live=round(float(s.mean()) * 100, 2) if len(s) else None, live_n=int(len(s)), hp=round(float(h.mean()) * 100, 2) if len(h) else None, hp_n=int(len(h)))
for combo in itertools.product((0, 1), repeat=4):
    k = ''.join(map(str, combo)); md = np.logical_and.reduce([Dd[m] == v for m, v in zip(M4, combo)])
    ms = np.logical_and.reduce([S[m] == v for m, v in zip(M4, combo)]); mh = np.logical_and.reduce([H[m] == v for m, v in zip(M4, combo)])
    out['combo'][k] = cell(md, ms, mh)
for k in range(5): out['intensity'][str(k)] = cell(Dd.INT == k, S.INT == k, H.INT == k)
out['all'] = cell(Dd.INT.notna(), S.INT.notna(), H.INT.notna())
out['grade_taken'] = {'0': [0.01, -1.68], '1': [0.10, -0.24], '2': [0.43, 0.79], '3': [0.41, 0.26], '4': [0.63, 0.31]}     # 757d taken trades: all eras, 2024-26 (%)
out['grade_win'] = {'0': [30, 117], '1': [32, 695], '2': [34, 1369], '3': [32, 1242], '4': [37, 328]}                                # 757d taken trades, all eras: win %, n
out['disp_low_edge'] = [0.31, 0.38, 0.36]                                                                                  # 757d low-dispersion minus high, 19-21 / 22-23 / 24-26 (%)
out['hp_both_on'] = dict(both=[-1.0, -1.2, -1.6, -0.2], neither=[-2.8, 2.2, 12.1, 9.0])                                    # 757c addendum: HP top-20% by era 2018 / 19-21 / 22-23 / 24-26 (%)
json.dump(out, open('/home/claude/wt_main/live_data/overlay_stats.json', 'w'), indent=1)
for k, v in out['combo'].items(): print(k, v)
