"""691 robustness (declared in IDEOLOGY.md): is the sweep+displacement tail lift (691 D) just a wider stop? RISK = distance from the flip close to the
initial stop (new level - BREAK_ATR x ATR) in ATR. Same flips as 691 (e691.pkl)."""
import sys, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from vector_core import BREAK_ATR
from report_689_reversal_regime import SP
from report_691_followups import contrast

Z = pd.read_pickle(SP + 'e691.pkl'); RAW = pd.read_pickle(SP + 'daily660.pkl'); rows = []
for tk, z in Z.groupby('tk'):
    q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']); q = q[(q.close > 0) & (q.high >= q.low)]
    q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    h, c = q.high.values.astype(float), q.close.values.astype(float); n = len(c)
    reg, lv, atr, _ = run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index)); reg, lv, atr = np.asarray(reg), np.asarray(lv), np.asarray(atr); pos = {d: k for k, d in enumerate(q.index)}
    for k, t in z.t.items():
        i = pos.get(t); x = next((j for j in range(i + 1, n) if reg[j] != 1), None)
        stop = lv[i] - BREAK_ATR * atr[i]; risk = c[i] - stop
        if not risk > 0: continue
        rows.append(dict(k=k, RISK=risk / atr[i], PK_R=(h[i + 1:x + 1].max() - c[i]) / risk, RET_R=(c[x] - c[i]) / risk))
Z = Z.join(pd.DataFrame(rows).set_index('k'), how='inner'); Z['RUN2R'] = (Z.PK_R >= 2).astype(float); Z['RET_Rc'] = Z.RET_R.clip(-5, 30)
tr = Z.y.between(2019, 2021)
print(f"691b: {len(Z)} flips; RISK (ATR) median {Z.RISK.median():.2f}; F_SD {Z[Z.F_SD == 1].RISK.median():.2f} vs rest {Z[Z.F_SD == 0].RISK.median():.2f}")
c = Z[tr].RISK.quantile([1 / 3, 2 / 3]).values; Z['RQ'] = np.searchsorted(c, Z.RISK.values)
print(f"(1) RUN3 by RISK tercile (train cuts {c[0]:.2f} / {c[1]:.2f}); base rate by tercile " + ' / '.join(f"{Z[Z.RQ == g].RUN3.mean():.0%}" for g in range(3)) + f"; F_SD share by tercile " + ' / '.join(f"{Z[Z.RQ == g].F_SD.mean():.1%}" for g in range(3)))
for g in range(3):
    s = Z[Z.RQ == g]; contrast(s, s.F_SD, 'RUN3', f'RISK T{g + 1} F_SD vs not', +1)
print('(2) linear probability RUN3 ~ F_SD + RISK + RISK^2, month-clustered')
for lab, s in (('all', Z), ('train', Z[tr]), ('test', Z[~tr])):
    X = sm.add_constant(np.c_[s.F_SD.values, s.RISK.values, s.RISK.values ** 2]); m = sm.OLS(s.RUN3.values, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(s.mon)[0]})
    print(f"  {lab:5s}: F_SD {m.params[1]:+.3f} [t {m.tvalues[1]:+.1f}], RISK {m.params[2]:+.3f} [t {m.tvalues[2]:+.1f}] (n {len(s)})")
for _, g in (('17-18', lambda y: y <= 2018), ('19-21', lambda y: (y >= 2019) & (y <= 2021)), ('22-23', lambda y: (y >= 2022) & (y <= 2023)), ('24-26', lambda y: y >= 2024)):
    s = Z[g(Z.y)]; m = sm.OLS(s.RUN3.values, sm.add_constant(np.c_[s.F_SD.values, s.RISK.values, s.RISK.values ** 2])).fit(); print(f"  era {_}: F_SD {m.params[1]:+.3f}")
print('(3) risk-scaled targets')
contrast(Z, Z.F_SD, 'RUN2R', 'P(peak >= 2x initial risk)', +1)
contrast(Z, Z.F_SD, 'RET_Rc', 'trade return / initial risk', +1)
print(f"  P(peak >= 1x risk): F_SD {np.mean(Z[Z.F_SD == 1].PK_R >= 1):.0%} vs {np.mean(Z[Z.F_SD == 0].PK_R >= 1):.0%}; >= 3x: {np.mean(Z[Z.F_SD == 1].PK_R >= 3):.0%} vs {np.mean(Z[Z.F_SD == 0].PK_R >= 3):.0%}")
