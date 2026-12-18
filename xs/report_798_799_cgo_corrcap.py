"""798 capital gains overhang gate + 799 correlation cap on the large-cap book (live rules). Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, '/home/claude/fartpie/xs')
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
N, BRK = 6, .08
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
D = pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/daily660.pkl')
U = sorted(C.tk.unique())
CL = pd.DataFrame({t: D[t]['close'] for t in U}).sort_index(); VO = pd.DataFrame({t: D[t]['volume'] for t in U}).reindex(CL.index)

# ---- 798 features: CGO (turnover-weighted cost basis) and close / 250d VWAP
def cgo(c, v):
    V = (0.008 * v / v.rolling(250, min_periods=120).mean().shift(1)).clip(upper=.2).fillna(0).values; p = c.values; rp = np.empty(len(p)); rp[0] = p[0]
    for i in range(1, len(p)): rp[i] = V[i] * p[i] + (1 - V[i]) * rp[i - 1] if np.isfinite(p[i]) else rp[i - 1]
    out = pd.Series(p / rp - 1, index=c.index); out[:250] = np.nan; return out
G = pd.DataFrame({t: cgo(CL[t].ffill(), VO[t].fillna(0)) for t in U})
VW = (CL * VO).rolling(250, min_periods=200).sum() / VO.rolling(250, min_periods=200).sum(); VWD = CL / VW - 1
di = CL.index.values
pos = np.searchsorted(di, C.entry.dt.normalize().values, 'left') - 1        # last daily close BEFORE the flip day
C['CGO'] = [G[t].iat[p] if p >= 0 else np.nan for t, p in zip(C.tk, pos)]
C['VWD'] = [VWD[t].iat[p] if p >= 0 else np.nan for t, p in zip(C.tk, pos)]
R = CL.pct_change(); RV = R.values; col = {t: i for i, t in enumerate(U)}; cache = {}
def corr(a, b, p):
    k = (min(a, b), max(a, b), p)
    if k not in cache:
        x, y = RV[p - 59:p + 1, col[a]], RV[p - 59:p + 1, col[b]]; m = np.isfinite(x) & np.isfinite(y)
        cache[k] = np.corrcoef(x[m], y[m])[0, 1] if m.sum() >= 40 else np.nan
    return cache[k]
C['dpos'] = pos
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())

def book(skip=None, brk=BRK, one=True, cthr=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0; blocked = []
    def realize(upto):
        nonlocal pend
        for xt, rr in sorted([q for q in pend if q[0] <= upto], key=lambda z: z[0]): real[0] += np.log1p(rr / N); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > upto]
    for e, x, r, tk, p in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values, Y.dpos.values):
        realize(e); op = [o for o in op if o[0] > e]
        if brk and hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t, h in hist if t < t0]; win = [h for t, h in hist if t >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-brk): continue
        if len(op) >= N: continue
        if one and any(k == tk for _, k in op): continue
        if cthr is not None and op:
            cs = [corr(tk, k, p) for _, k in op]
            if np.nanmax(cs + [-1]) > cthr: blocked.append(r); continue
        op.append((x, tk)); pend.append((x, r)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n, blocked

def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:34s} trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
r782, n782, _ = book(brk=0, one=False); print('check: 782 research book (no breaker, doubles) ' + fmt('', r782, n782))
base, nb, _ = book(); print('\nLIVE-RULES BOOK (6 slots, ratio order, 8% breaker, one per name)'); print(fmt('BASE', base, nb))
def trial(nm, r, n):
    ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}"); return ok

print('\n798 CAPITAL GAINS OVERHANG')
yr = C.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
for f in ('CGO', 'VWD'):
    tr = C[yr <= 2021][f].dropna(); q1, q2 = tr.quantile([1 / 3, 2 / 3]); C[f + 'T'] = np.select([C[f] < q1, C[f] > q2], [0, 2], 1); C.loc[C[f].isna(), f + 'T'] = 1
    print(f"  {f} tercile cuts (2019-21): {q1:+.1%} / {q2:+.1%}; coverage {C[f].notna().mean():.0%}; latest median {C[C.entry.dt.year == 2026][f].median():+.1%}")
    for en, a, b in ERAS:
        s = C[yr.between(a, b)]; g = s.groupby(f + 'T').ret.agg(['mean', 'size', lambda z: (z > 0).mean()])
        print(f"    {f} {en}: " + ' | '.join(f"{['LOW','MID','HIGH'][int(k)]} {v['mean']*100:+.2f}% n{int(v['size'])} w{v['<lambda_0>']:.0%}" for k, v in g.iterrows()))
r, n, _ = book(skip=(C.CGOT == 0).values); ok798 = trial('PRIMARY skip CGO bottom third', r, n)
r, n, _ = book(skip=(C.CGOT == 2).values); trial('(info) skip CGO top third', r, n)
r, n, _ = book(skip=(C.VWDT == 0).values); trial('(info) skip VWAP-250 bottom third', r, n)

print('\n799 CORRELATION CAP (60d daily-return corr with any held name)')
res = {}
for thr in (.75, .60, .85):
    r, n, bl = book(cthr=thr); res[thr] = (r, n, bl)
    ok = trial(f"{'PRIMARY' if thr == .75 else '(info)'} cap {thr:.2f}", r, n)
    print(f"      blocked {len(bl)} entries, their mean return {np.mean(bl)*100:+.2f}% (win {np.mean(np.array(bl) > 0):.0%}) vs base trades {C.ret.mean()*100:+.2f}%")
    if thr == .75: ok799 = ok
# what the cap blocks: typical pairs
print(f"\nVERDICT 798 {'PASS' if ok798 else 'FAIL'} | 799 {'PASS' if ok799 else 'FAIL'}")
C[['tk', 'entry', 'ret', 'CGO', 'VWD', 'CGOT']].to_pickle('/home/claude/data772/c798.pkl')
