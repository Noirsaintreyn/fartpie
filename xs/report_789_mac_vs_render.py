"""789: Mac math (8% breaker) vs Render math (breaker off), each with and without one slot per name. 505's clone."""
import numpy as np, pandas as pd
from collections import deque
W = pd.read_parquet('/mnt/user-data/uploads/fartpie/xs/ext/wide_T.parquet'); T = W[W.sp & (W.ratio >= 1.5)].copy(); T['entry'] = pd.to_datetime(T.entry); T['exit'] = pd.to_datetime(T.exit)
T = T.sort_values(['entry', 'ratio', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').reset_index(drop=True)
def sim(a, b, brk=.08, one=False, n=6, cut=840):
    Z = T[(T.entry >= a) & (T.entry < b) & ((T.entry.dt.hour * 60 + T.entry.dt.minute) < cut)]; E, X, R, K = Z.entry.values, Z.exit.values, Z.ret.values, Z.tk.values
    op = []; pend = []; real = 0.0; hist = []; win = deque(); lvl0 = [0.0]; w = 1 / n; taken = 0; dup = 0
    def realize(upto):
        nonlocal real, pend
        for xt, rr in sorted([p for p in pend if p[0] <= upto], key=lambda z: z[0]): real += np.log1p(rr * w); hist.append((xt, real)); win.append((xt, real))
        pend = [p for p in pend if p[0] > upto]
    def brk_on(t):
        if not brk or not hist: return False
        t0 = t - np.timedelta64(28, 'D')
        while win and win[0][0] < t0: lvl0[0] = win.popleft()[1]
        return real - max([lvl0[0]] + [h for _, h in win]) < np.log1p(-brk)
    for i in range(len(Z)):
        e = E[i]
        for x in sorted(x for x, _ in op if x <= e): realize(x)
        op = [(y, k) for y, k in op if y > e]; realize(e)
        if brk_on(e) or len(op) >= n: continue
        held = any(k == K[i] for _, k in op)
        if one and held: continue
        dup += held; op.append((X[i], K[i])); pend.append((X[i], R[i])); taken += 1
    realize(np.datetime64('2100-01-01'))
    s = pd.Series([h for _, h in hist], index=pd.DatetimeIndex([t for t, _ in hist])).sort_index(); eq = np.exp(s.groupby(s.index.normalize()).last()); y = max((eq.index[-1] - eq.index[0]).days / 365.25, .1)
    cagr = eq.iloc[-1] ** (1 / y) - 1; dd = (eq / eq.cummax() - 1).min(); d = eq.reindex(pd.bdate_range(eq.index[0], eq.index[-1])).ffill().pct_change().dropna()
    return dict(cagr=cagr, dd=dd, cal=cagr / -dd if dd < 0 else np.nan, sh=d.mean() / d.std() * np.sqrt(252) if d.std() > 0 else np.nan, n=taken, dup=dup)
P = {'2019-21': ('2019-01-01', '2022-01-01'), '2022-26': ('2022-01-01', '2027-01-01'), '2019-26': ('2019-01-01', '2027-01-01'), '2026 YTD': ('2026-01-01', '2027-01-01')}
print(f"789: data {T.entry.min():%Y-%m-%d} to {T.entry.max():%Y-%m-%d}. CAGR / maxDD / Calmar / Sharpe")
for nm, brk, one in (('MAC: 8% breaker, doubles', .08, False), ('RENDER: no breaker, doubles', 0, False), ('8% breaker, one per name', .08, True), ('no breaker, one per name', 0, True)):
    row = {k: sim(np.datetime64(a), np.datetime64(b), brk=brk, one=one) for k, (a, b) in P.items()}
    print(f"  {nm:30s} " + ' | '.join(f"{k} {r['cagr']:+.1%} / {r['dd']:.1%} / {r['cal']:.2f} / {r['sh']:.2f}" for k, r in row.items()) + f" | trades {row['2019-26']['n']}, doubled {row['2019-26']['dup']}")
