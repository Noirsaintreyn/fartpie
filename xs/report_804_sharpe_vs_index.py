"""804 (descriptive): live-rules large-cap book Sharpe, daily mark-to-market, full and OOS (2022+), vs SPY and QQQ on the same days."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
N, BRK, COST = 6, .08, 2e-4
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
A = pd.read_pickle(SP + 't713A.pkl'); OP, CL = A['OP'], A['CL']
END = min(s.index.max() for s in CL.values()); END = pd.Timestamp(END).normalize()
Y = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable')
op = []; pend = []; real = [0.0]; hist = []; taken = []
for e, x, r, tk in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
    for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / N); hist.append((xt, real[0]))
    pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
    if hist:
        t0 = e - np.timedelta64(28, 'D'); pre = [h for t, h in hist if t < t0]; win = [h for t, h in hist if t >= t0]
        if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-BRK): continue
    if len(op) >= N or any(k == tk for _, k in op): continue
    op.append((x, tk)); pend.append((x, r)); taken.append((tk, pd.Timestamp(e), pd.Timestamp(x), r))
st = taken[0][1].normalize()
RAW = pd.read_pickle(SP + 'daily660.pkl'); spy = RAW['SPY']['close']; qqq = RAW['QQQ']['close']
Dx = spy.index[(spy.index >= st) & (spy.index <= END)]
Rr = pd.Series(0.0, index=Dx); real_b = pd.Series(0.0, index=Dx); used = 0; fb = 0; chk = []
for tk, e, x, r in taken:
    if x.normalize() > END: continue
    p0, p1 = OP[tk].get(e), OP[tk].get(x); d0, d1 = e.normalize(), x.normalize()
    if p0 is None or p1 is None or not p0 > 0: fb += 1; Rr[Rr.index >= d1][:1] += 0; Rr.loc[Rr.index[Rr.index >= d1][0]] += r / N; continue
    chk.append((p1 / p0 - 1, r)); c = CL[tk]; mid = c[(c.index >= d0) & (c.index < d1)]
    path = pd.concat([pd.Series([p0], index=[d0 - pd.Timedelta(seconds=1)]), mid, pd.Series([p1 * (1 - COST)], index=[d1])])
    rr = path.pct_change().dropna(); rr.index = rr.index.normalize(); rr = rr.groupby(level=0).apply(lambda z: (1 + z).prod() - 1)
    Rr = Rr.add(rr.reindex(Dx).fillna(0) / N, fill_value=0); used += 1
    real_b.loc[real_b.index[real_b.index >= d1][0]] += r / N
chk = np.array(chk); print(f"trades taken {len(taken)}, marked {used}, fallback {fb}; window {Dx[0]:%Y-%m-%d} -> {Dx[-1]:%Y-%m-%d}; corr(price ret, ledger ret) {np.corrcoef(chk[:,0], chk[:,1])[0,1]:.3f}")
def st_(s):
    s = s.dropna(); e = (1 + s).cumprod(); yr = (s.index[-1] - s.index[0]).days / 365.25
    return s.mean() / s.std() * 252 ** .5, e.iloc[-1] ** (1 / yr) - 1, (e / e.cummax() - 1).min(), s.std() * 252 ** .5
S = {'BOOK (daily MTM)': Rr, 'BOOK (booked at exit)': real_b, 'SPY': spy.pct_change().reindex(Dx), 'QQQ': qqq.pct_change().reindex(Dx)}
P = {'FULL': (Dx[0], Dx[-1]), 'IS 2019-21': ('2019', '2021'), 'OOS 2022+': ('2022', str(Dx[-1].date())), '22-23': ('2022', '2023'), '24-26': ('2024', str(Dx[-1].date()))}
for pn, (a, b) in P.items():
    print(f"\n{pn} ({pd.Timestamp(a):%Y-%m-%d} -> {pd.Timestamp(b):%Y-%m-%d})")
    for k, s in S.items():
        sh, cg, dd, vol = st_(s[a:b]); print(f"  {k:22s} Sharpe {sh:5.2f} | CAGR {cg:+6.1%} | vol {vol:5.1%} | maxDD {dd:6.1%}")
pd.DataFrame(S).to_parquet('/home/claude/data772/r804.parquet')
