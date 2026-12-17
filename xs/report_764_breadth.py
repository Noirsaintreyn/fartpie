"""Report 764 (IDEOLOGY 764): low S&P breadth outside the high-prob picks. Declared before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_713_dealer_learner import naive
from report_757_macro_intensity import prior
R = pd.read_pickle(SP + 'r759.pkl')[['BRK_SP']]
H = pd.read_pickle(SP + 's757c.pkl'); H = H.drop(columns=[c for c in ('BRK_SP',) if c in H]); H = pd.concat([H.reset_index(drop=True), prior(R, H.t.values)], axis=1)
Q = pd.read_pickle(SP + 's747.pkl').reset_index(drop=True); Q['d'] = naive(pd.to_datetime(Q.d)); Q = pd.concat([Q, prior(R, Q.d.values)], axis=1)
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
def show(name, X, tcol, rcol):
    y = pd.DatetimeIndex(X[tcol]).year; ok = True; out = []
    for en, a, b in ERAS:
        e = (y >= a) & (y <= b); lo, hi = X[e & (X.BRK_SP == 0)][rcol], X[e & (X.BRK_SP == 1)][rcol]
        if min(len(lo), len(hi)) >= 30: ok &= bool(lo.mean() > hi.mean())
        out.append(f"{en}: low {lo.mean():+.2%} (n {len(lo)}) vs high {hi.mean():+.2%} (n {len(hi)}) -> {lo.mean() - hi.mean():+.2%}")
    print(f"  {name}\n    " + '\n    '.join(out) + f"\n    low breadth better in every era (>= 30 a side): {'YES' if ok else 'no'}")
    return ok
print('764: low S&P breadth (share of S&P daily vectors bull below its 252-day median) vs high, mean net per flip')
a = show('(a) S&P daily flips the learner did NOT pick (other 80%)', H[~H.TOP], 't', 'net')
show('    reference: the learner TOP 20% (where 759 found it)', H[H.TOP], 't', 'net')
show('    all S&P daily flips', H, 't', 'net')
show('(b) sub-$5 daily flips (747 set)', Q, 'd', 'net')
print(f"\n764 CONFIRMED on (a): {'YES' if a else 'no'}")
