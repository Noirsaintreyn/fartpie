import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import report_711_rsi2_daily as M
from report_689_reversal_regime import SP
RAW = pd.read_pickle(SP + 'daily660.pkl'); PIT = json.load(open('/home/claude/wt_main/sp500_pit_membership.json'))
months = sorted(PIT); allpit = set(t.replace('.', '-') for m in months for t in PIT[m])
names = sorted(t for t in allpit if t in RAW and t != 'SPY'); print('point-in-time members ever:', len(allpit), 'with bars:', len(names))
C, R2, S2 = {}, {}, {}
for tk in names:
    q = M.clean(RAW[tk])
    if len(q) < 260: continue
    C[tk] = q.close; R2[tk] = M.rsi2(q.close); S2[tk] = q.close.rolling(200).mean()
C = pd.DataFrame(C).sort_index(); C = C[C.index >= '2017-01-01']; R2 = pd.DataFrame(R2).reindex(C.index); S2 = pd.DataFrame(S2).reindex(C.index)
MEM = pd.DataFrame(False, index=C.index, columns=C.columns)
for d in C.index:
    m = max([x for x in months if x <= d.strftime('%Y-%m')] or [months[0]]); mem = set(t.replace('.', '-') for t in PIT[m]); MEM.loc[d] = [c in mem for c in C.columns]
Cv, Rv, Sv, Mv = C.values, R2.values, S2.values, MEM.values; days = C.index; pos = {}; rets = []; trades = []
for k in range(1, len(days)):
    r = sum((Cv[k, j] / Cv[k - 1, j] - 1) / 10 for j in pos if np.isfinite(Cv[k, j]) and np.isfinite(Cv[k - 1, j]))
    for j in [j for j in pos if Rv[k, j] > 70 or not np.isfinite(Cv[k, j])]:
        trades.append(Cv[k, j] / pos[j] - 1 - .0008 if np.isfinite(Cv[k, j]) else 0.0); pos.pop(j); r -= .0004 / 10
    free = 10 - len(pos)
    if free:
        cond = np.isfinite(Rv[k]) & (Rv[k] < 10) & np.isfinite(Sv[k]) & (Cv[k] > Sv[k]) & Mv[k]
        for j in sorted([j for j in np.where(cond)[0] if j not in pos], key=lambda j: Rv[k, j])[:free]: pos[j] = Cv[k, j]; r -= .0004 / 10
    rets.append(r)
s = pd.Series(rets, index=days[1:])
def st(x): e = (1 + x).cumprod(); y = (x.index[-1] - x.index[0]).days / 365.25; return e.iloc[-1] ** (1 / y) - 1, (e / e.cummax() - 1).min(), x.mean() / x.std() * 252 ** .5
c_, dd, sh = st(s['2018':]); print(f"B1 point-in-time members: trades {len(trades)} win {np.mean(np.array(trades) > 0):.0%} avg {np.mean(trades):+.2%} | CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%} | eras " + ' '.join(f"{n} {st(s[a:b])[0]:+.1%}" for n, a, b in (('2018', '2018', '2018'), ('19-21', '2019', '2021'), ('22-23', '2022', '2023'), ('24-26', '2024', '2026'))))
LC = pd.read_parquet('/mnt/user-data/uploads/fartpie/xs/ext/site_gate_daily.parquet')['live_nobrk']; LC.index = pd.to_datetime(LC.index)
J = pd.concat([s.rename('rsi2'), LC.rename('lc')], axis=1).dropna(); J = J[(J.index >= '2019-08-13') & (J.index <= '2026-10-20')]
print(f"daily return correlation with the live large-cap book: {J.corr().iloc[0, 1]:+.2f} (n {len(J)})")
for w in (0.0, 0.25, 0.5):
    b = (1 - w) * J.lc + w * J.rsi2; c_, dd, sh = st(b); print(f"  blend {int((1-w)*100)}% large-cap / {int(w*100)}% RSI2: CAGR {c_:+.1%} Sharpe {sh:.2f} maxDD {dd:.1%}")
