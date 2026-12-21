"""811: rank same-time large-cap flips by continuous 808 scores / a rolling-lookback ridge learner (options-ratio universe kept). Declared in IDEOLOGY.md before results."""
import sys, numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
import lib808 as L
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
PX = L.load_px805(); SPY = PX['SPY'].close
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
LCd = L.load_lc(); cal = SPY.index[SPY.index >= '2017-01-03']; names = sorted(LCd)
pos = np.clip(cal.searchsorted(C.entry.dt.normalize().values, 'left') - 1, 0, len(cal) - 1)   # prior close
# ---- per-name daily score series
S = {k: {} for k in ('R1', 'R2', 'R3', 'R4')}
for t in names:
    q = LCd[t]; h, l, c = q.high.values, q.low.values, q.close.values; a14 = L.atr(h, l, c, 14); N = L.atr(h, l, c, 20)
    ad, p, m = L.adx(h, l, c); S['R1'][t] = pd.Series(ad * np.sign(p - m), q.index)
    hi55 = pd.Series(h, q.index).rolling(55).max().shift(1).values; S['R2'][t] = pd.Series((c - hi55) / N, q.index)
    top, bot, botb = L.gann_swings(h, l); S['R3'][t] = pd.Series((c - top) / a14, q.index)
    n = np.arange(len(c)) - botb; ab = np.where(botb >= 0, a14[np.clip(botb, 0, None)], np.nan)
    S['R4'][t] = pd.Series(np.where((botb >= 0) & (n > 0), (c - bot) / (ab * n), np.nan), q.index)
F = pd.DataFrame(index=C.index)
for k, d in S.items():
    M = pd.DataFrame(d).reindex(cal).values; ci = {t: i for i, t in enumerate(names)}
    F[k] = [M[p, ci[t]] for t, p in zip(C.tk, pos)]
CL = pd.DataFrame({t: LCd[t].close for t in names}).reindex(cal); mom = (CL.shift(21) / CL.shift(252) - 1)
me = np.where(cal.month != np.r_[cal.month[1:], 0])[0]; mpct = {p: mom.iloc[p].rank(pct=True) for p in me}
mp = np.array(sorted(mpct)); F['R5'] = [mpct[mp[np.searchsorted(mp, p, 'right') - 1]].get(t, np.nan) if np.searchsorted(mp, p, 'right') > 0 else np.nan for t, p in zip(C.tk, pos)]
SI = pd.read_pickle('/home/claude/data808/si.pkl'); SI['avail'] = pd.to_datetime(SI.settlementDate) + pd.offsets.BDay(8)
SI = SI[SI.symbolCode.isin(names) & SI.daysToCoverQuantity.notna()]; dp = {}
for av, g in SI.groupby('avail'):
    p = cal.searchsorted(av)
    if p < len(cal): dp[p] = g.set_index('symbolCode').daysToCoverQuantity.rank(pct=True)
sp = np.array(sorted(dp)); F['R6'] = [dp[sp[np.searchsorted(sp, p, 'right') - 1]].get(t, np.nan) if np.searchsorted(sp, p, 'right') > 0 else np.nan for t, p in zip(C.tk, pos)]
F['R7'] = pickle.load(open('/home/claude/data808/r810.pkl', 'rb'))['FL']['F5 4h fake breakdown'].values
F['LR'] = np.log(C.RATIO.clip(lower=1e-3))
print('feature coverage: ' + ', '.join(f"{k} {F[k].notna().mean():.0%}" for k in F.columns), flush=True)
# ---- R8 rolling ridge on the last 300 exited flips
X = F[['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'LR']].copy(); X = X.fillna(X.median()); Xv = X.values; y = C.ret.values
ent = C.entry.values; ex = C.exit.values; ordx = np.argsort(ex); ex_sorted = ex[ordx]; pred = np.full(len(C), np.nan)
for d, idx in C.groupby(C.entry.dt.normalize()).groups.items():
    idx = np.asarray(idx); t0 = ent[idx].min(); k = np.searchsorted(ex_sorted, t0, 'left')
    if k < 100: continue
    tr = ordx[max(0, k - 300):k]; Xt = Xv[tr]; mu, sd = Xt.mean(0), Xt.std(0) + 1e-9; Z = (Xt - mu) / sd
    w = np.linalg.solve(Z.T @ Z + np.eye(Z.shape[1]), Z.T @ (y[tr] - y[tr].mean())); pred[idx] = ((Xv[idx] - mu) / sd) @ w
F['R8'] = pred
ic = {k: pd.Series(F[k]).corr(pd.Series(y), method='spearman') for k in ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8', 'LR']}
print('rank correlation with trade return (all candidates): ' + ', '.join(f"{k} {v:+.3f}" for k, v in ic.items()), flush=True)
# ---- books
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(score=None):
    Y = C.assign(pr=0.0 if score is None else -pd.Series(score).fillna(-1e9).values)
    Y = Y.sort_values(['entry', 'pr', 'RATIO', 'h1', 'tk'], ascending=[True, True, False, True, True], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0
    for e, x, r, tk in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / 6); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t, h in hist if t < t0]; win = [h for t, h in hist if t >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-.08): continue
        if len(op) >= 6 or any(k == tk for _, k in op): continue
        op.append((x, tk)); pend.append((x, r)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / 6
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:30s} trades {n:5d} | CAGR {c[1]:+6.1%} Sh {c[0]:.2f} DD {c[2]:6.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print('\n' + fmt('BASE (ratio order)', base, nb))
NM = {'R1': 'R1 ADX', 'R2': 'R2 Turtle breakout', 'R3': 'R3 Gann swing', 'R4': 'R4 Gann angle speed', 'R5': 'R5 momentum pct', 'R6': 'R6 most shorted pct', 'R7': 'R7 4h spring', 'R8': 'R8 rolling ridge learner'}
res = []
for k, nm in NM.items():
    r, n = book(F[k]); ok, ne, p = verdict(r, base, bd); res.append((nm, ok)); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)
print('\nPASSES:', [n for n, o in res if o] or 'none', 'of', len(res))
F.to_pickle('/home/claude/data808/f811.pkl')
