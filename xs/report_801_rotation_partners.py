"""801: money leaving the anti-correlated side (stocks + TLT) around large-cap flips. Declared in IDEOLOGY.md before results."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
N, BRK = 6, .08
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
RAW = pd.read_pickle(SP + 'daily660.pkl'); SEC = json.load(open(SP + 'sectors667.json'))
B = pd.read_pickle('/home/claude/data772/r777.pkl')['B'].sort_index()
U = sorted(C.tk.unique()); PAN = [t for t in B.columns if t in SEC and t in RAW]
CL = pd.DataFrame({t: RAW[t]['close'] for t in PAN}).reindex(B.index); R = CL.pct_change()
Bv = B[PAN].values; di = B.index.values
# turned bear / bull within the last 5 sessions and still in that state
tb = np.zeros_like(Bv, dtype=bool); tu = np.zeros_like(Bv, dtype=bool)
chg_dn = np.vstack([np.zeros((1, Bv.shape[1]), bool), (Bv[1:] == 0) & (Bv[:-1] == 1)]); chg_up = np.vstack([np.zeros((1, Bv.shape[1]), bool), (Bv[1:] == 1) & (Bv[:-1] == 0)])
for k in range(5):
    tb[k:] |= chg_dn[:len(Bv) - k] if k else chg_dn; tu[k:] |= chg_up[:len(Bv) - k] if k else chg_up
tb &= (Bv == 0); tu &= (Bv == 1)
pcol = {t: i for i, t in enumerate(PAN)}
# TLT daily vector
T = pd.read_pickle('/home/claude/data772/bonds774.pkl')['TLT']['d'].sort_index()
regT, _, _, _ = run_state_machine(T.assign(datetime=T.index)[['open', 'high', 'low', 'close', 'volume', 'datetime']])
rs = pd.Series(regT, T.index); tlt_dn = pd.Series(False, T.index); tlt_up = pd.Series(False, T.index)
for k in range(5):
    tlt_dn |= ((rs == -1) & (rs.shift(1) != -1)).shift(k, fill_value=False); tlt_up |= ((rs == 1) & (rs.shift(1) != 1)).shift(k, fill_value=False)
tlt_dn &= rs == -1; tlt_up &= rs == 1
# per flip: prior close position
pos = np.searchsorted(di, C.entry.dt.normalize().values, 'left') - 1; C['p'] = pos
RV = R.values; out = np.full(len(C), np.nan); inn = np.full(len(C), np.nan); npart = np.zeros(len(C), int); mc = np.full(len(C), np.nan)
for p, idx in C.groupby('p').groups.items():
    if p < 125: continue
    W = RV[p - 119:p + 1]; ok = np.isfinite(W).sum(0) >= 100
    mu = np.nanmean(W, 0); sd = np.nanstd(W, 0); Z = np.where(np.isfinite(W), (W - mu) / np.where(sd > 0, sd, np.nan), 0); Z = np.nan_to_num(Z)
    for i in idx:
        tk = C.tk.iat[i]
        if tk not in pcol: continue
        j = pcol[tk]; cr = Z[:, j] @ Z / 119.0; cr[~ok] = np.nan; cr[j] = np.nan
        order = np.argsort(np.where(np.isfinite(cr), cr, 9))[:10]; order = [o for o in order if cr[o] < -0.10]
        npart[i] = len(order)
        if order:
            out[i] = tb[p, order].mean(); inn[i] = tu[p, order].mean(); mc[i] = np.nanmean(cr[order])
C['OUT'], C['IN'], C['NP'], C['MC'] = out, inn, npart, mc; C['ROT'] = C.OUT - C.IN
C['GRP'] = np.where(C.NP == 0, 'NONE', np.where(C.ROT >= .2 - 1e-9, 'FED', np.where(C.ROT <= -.2 + 1e-9, 'COMPETED', 'NEUTRAL')))
tdi = T.index.values; tp = np.searchsorted(tdi, C.entry.dt.normalize().values, 'left') - 1
C['TLT'] = np.where(tlt_dn.values[tp], 'TLT_OUT', np.where(tlt_up.values[tp], 'TLT_IN', 'TLT_FLAT'))
yr = C.entry.dt.year; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
print(f"partners: median n {np.median(C.NP):.0f}, flips with >= 1 partner {np.mean(C.NP > 0):.0%}, mean partner corr {np.nanmean(C.MC):+.2f}")
top = pd.Series([PAN[0]]).iloc[:0]
for col, order in (('GRP', ['FED', 'NEUTRAL', 'COMPETED', 'NONE']), ('TLT', ['TLT_OUT', 'TLT_FLAT', 'TLT_IN'])):
    print(f"\nper flip by {col} (mean ret, n, win):")
    for g in order:
        s = C[C[col] == g]
        print(f"  {g:9s} all {s.ret.mean()*100:+.3f}% n{len(s):5d} w{(s.ret > 0).mean():.0%} | " + ' | '.join(f"{e} {s[yr.loc[s.index].between(a, b)].ret.mean()*100:+.3f}% n{int(yr.loc[s.index].between(a, b).sum())}" for e, a, b in ERAS))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(skip=None, first=None):
    Y = C if skip is None else C[~skip]
    Y = Y.assign(pr=0 if first is None else (~first.loc[Y.index]).astype(int)).sort_values(['entry', 'pr', 'RATIO', 'h1', 'tk'], ascending=[True, True, False, True, True], kind='stable')
    op = []; pend = []; real = [0.0]; hist = []; pnl = {}; n = 0
    for e, x, r, tk in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.tk.values):
        for xt, rr in sorted([q for q in pend if q[0] <= e], key=lambda z: z[0]): real[0] += np.log1p(rr / N); hist.append((xt, real[0]))
        pend = [q for q in pend if q[0] > e]; op = [o for o in op if o[0] > e]
        if hist:
            t0 = e - np.timedelta64(28, 'D'); pre = [h for t, h in hist if t < t0]; win = [h for t, h in hist if t >= t0]
            if real[0] - max([pre[-1] if pre else 0.0] + win) < np.log1p(-BRK): continue
        if len(op) >= N or any(k == tk for _, k in op): continue
        op.append((x, tk)); pend.append((x, r)); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:30s} trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print('\nBOOKS (live rules)'); print(fmt('BASE', base, nb))
for nm, kw in (('PRIMARY skip COMPETED', dict(skip=(C.GRP == 'COMPETED').values)), ('(info) FED first', dict(first=(C.GRP == 'FED'))),
               ('(info) skip TLT_IN', dict(skip=(C.TLT == 'TLT_IN').values)), ('(info) skip FED (opposite)', dict(skip=(C.GRP == 'FED').values))):
    r, n = book(**kw); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
C[['tk', 'entry', 'ret', 'NP', 'MC', 'OUT', 'IN', 'ROT', 'GRP', 'TLT']].to_pickle('/home/claude/data772/c801.pkl')
