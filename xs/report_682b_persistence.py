"""682 follow-up: autocorrelation of the shadow flip book's own returns by era (does the book trend in 24-26 and mean-revert before?)."""
import sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); D = pd.read_pickle(SP + 'e677d.pkl'); parts = {'ALL': [], 'HV': []}
for tk, z in D.groupby('tk'):
    q = RAW[tk].dropna(subset=['open', 'high', 'low', 'close']).copy(); q.index = pd.to_datetime(q.index).tz_localize(None) if getattr(q.index, 'tz', None) else pd.to_datetime(q.index)
    reg = np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]); c = q.close.values; ix = q.index; where = {d: k for k, d in enumerate(ix)}
    for _, row in z.iterrows():
        i = where.get(row.t); x = next((j for j in range(i + 1, len(c)) if reg[j] != 1), None) if i is not None else None
        if x is None: continue
        dr = c[i + 1:x + 1] / c[i:x] - 1; dr[0] -= 0.0004; dr[-1] -= 0.0004; s = pd.Series(dr, index=ix[i + 1:x + 1])
        parts['ALL'].append(s); (parts['HV'].append(s) if row.hv else None)
ERAS = (('17-18', 2017, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
for nm, L in parts.items():
    v = pd.concat(L); r = (v.groupby(level=0).sum() / v.groupby(level=0).count()); r = r[r.index >= '2017-07-01']
    for f, lab in (('W-FRI', 'weekly'), ('4W-FRI', '4-week')):
        w = (1 + r).resample(f).prod() - 1; out = []
        for e, a, b in ERAS:
            s = w[(w.index.year >= a) & (w.index.year <= b)]; n = len(s); ac = s.autocorr(1); out.append(f"{e} {ac:+.2f} (n {n}, 2se {2 / np.sqrt(n):.2f})")
        print(f"{nm} {lab} lag-1 autocorr: " + ' | '.join(out) + f" | all {w.autocorr(1):+.2f}")
