"""802 (post hoc, declared): QUIET / TLT_QUIET books, grade point, and a fresh confirm on the panel's daily flips. See IDEOLOGY.md."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
N, BRK = 6, .08; ERAS = (('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
C = pd.read_pickle('/home/claude/data772/f782.pkl').reset_index(drop=True)
c8 = pd.read_pickle('/home/claude/data772/c801.pkl').reset_index(drop=True)
assert (c8.tk.values == C.tk.values).all() and (c8.entry.values == C.entry.values).all()
for k in ('OUT', 'IN', 'NP', 'TLT'): C[k] = c8[k]
def flags(D):
    act = (D.OUT >= .2 - 1e-9) | (D.IN >= .2 - 1e-9); D['QUIET'] = ~act.fillna(False); D['TQ'] = D.TLT == 'TLT_FLAT'; return D
C = flags(C); yr = C.entry.dt.year
print(f"large-cap candidates: QUIET {C.QUIET.mean():.0%}, TLT quiet {C.TQ.mean():.0%}, both {(C.QUIET & C.TQ).mean():.0%}")
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable')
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
    c = mstats(r); return f"  {nm:34s} trades {n:5d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print('\nBOOKS (live rules)'); print(fmt('BASE', base, nb)); BOOK = {}
for nm, m in (('Q  skip ACTIVE', ~C.QUIET), ('T  skip TLT flipped', ~C.TQ), ('QT keep only QUIET & TLT quiet', ~(C.QUIET & C.TQ)),
              ('QB skip partners-turned-bull (801)', C.ROT_IN if 'ROT_IN' in C else (C.IN - C.OUT >= .2 - 1e-9) & (C.NP > 0))):
    r, n = book(m.values); ok, ne, p = verdict(r, base, bd); BOOK[nm[:2].strip()] = ok; print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")

# ---- grade
S = pd.read_pickle('/home/claude/data772/s776.pkl').merge(C[['tk', 'entry', 'h1', 'QUIET', 'TQ']].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left')
print(f"\nGRADE (taken trades, n {len(S)}, matched {S.QUIET.notna().mean():.0%})"); sy = S.entry.dt.year
for col in ('QUIET', 'TQ'):
    print(f"  by GRADE x {col} (mean per trade, quiet | active):")
    for g in range(5):
        s = S[S.GRADE == g]; a, b = s[s[col] == True].ret, s[s[col] == False].ret
        print(f"    G{g}: {a.mean()*100:+.2f}% n{len(a):4d} | {b.mean()*100:+.2f}% n{len(b):4d}")
    S['G5'] = S.GRADE + S[col].fillna(False).astype(int)
    for gc in ('GRADE', 'G5'):
        hi_cut = 3 if gc == 'GRADE' else 4; lo_cut = 1 if gc == 'GRADE' else 2
        sp = [S[sy.between(a, b) & (S[gc] >= hi_cut)].ret.mean() - S[sy.between(a, b) & (S[gc] <= lo_cut)].ret.mean() for _, a, b in ERAS]
        print(f"    {gc:5s} top-minus-bottom ({'>=3 vs <=1' if gc == 'GRADE' else '>=4 vs <=2'}) by era: " + ' | '.join(f"{e} {v*100:+.2f}pp" for (e, _, _), v in zip(ERAS, sp)))

# ---- fresh confirm: panel daily flips (not the 54 book names)
RAW = pd.read_pickle(SP + 'daily660.pkl'); SEC = json.load(open(SP + 'sectors667.json'))
B = pd.read_pickle('/home/claude/data772/r777.pkl')['B'].sort_index(); U = set(C.tk.unique())
PAN = [t for t in B.columns if t in SEC and t in RAW]; CL = pd.DataFrame({t: RAW[t]['close'] for t in PAN}).reindex(B.index)
Bv = B[PAN].values; di = B.index.values; RV = CL.pct_change().values; CV = CL.values
chg_dn = np.vstack([np.zeros((1, Bv.shape[1]), bool), (Bv[1:] == 0) & (Bv[:-1] == 1)]); chg_up = np.vstack([np.zeros((1, Bv.shape[1]), bool), (Bv[1:] == 1) & (Bv[:-1] == 0)])
tb = np.zeros_like(chg_dn); tu = np.zeros_like(chg_up)
for k in range(5): tb[k:] |= chg_dn[:len(Bv) - k]; tu[k:] |= chg_up[:len(Bv) - k]
tb &= (Bv == 0); tu &= (Bv == 1)
T = pd.read_pickle('/home/claude/data772/bonds774.pkl')['TLT']['d'].sort_index()
regT, _, _, _ = run_state_machine(T.assign(datetime=T.index)[['open', 'high', 'low', 'close', 'volume', 'datetime']]); rs = pd.Series(regT, T.index)
tflip = pd.Series(False, T.index)
for k in range(5): tflip |= ((rs != rs.shift(1)) & rs.shift(1).notna()).shift(k, fill_value=False)
tflip_d = tflip.reindex(B.index, method='ffill').fillna(False).values
p0 = np.searchsorted(di, np.datetime64('2019-08-13')); rows = []
for p in range(max(p0, 126), len(di) - 1):
    js = [j for j in np.where(chg_up[p])[0] if PAN[j] not in U]
    if not js: continue
    q = p - 1; W = RV[q - 119:q + 1]; ok = np.isfinite(W).sum(0) >= 100
    mu = np.nanmean(W, 0); sd = np.nanstd(W, 0); Z = np.nan_to_num(np.where(np.isfinite(W), (W - mu) / np.where(sd > 0, sd, np.nan), 0))
    CR = Z[:, js].T @ Z / 119.0
    for r_, j in enumerate(js):
        if not (ok[j] and np.isfinite(CV[p, j])): continue
        down = np.where(Bv[p + 1:, j] == 0)[0]
        if not len(down): continue
        x = p + 1 + down[0]; ret = CV[x, j] / CV[p, j] - 1 - .001
        if not np.isfinite(ret): continue
        cr = CR[r_].copy(); cr[~ok] = np.nan; cr[j] = np.nan
        o = np.argsort(np.where(np.isfinite(cr), cr, 9))[:10]; o = [i for i in o if cr[i] < -.10]
        out = tb[q, o].mean() if o else np.nan; inn = tu[q, o].mean() if o else np.nan
        rows.append(dict(tk=PAN[j], d=di[p], ret=ret, NP=len(o), OUT=out, IN=inn, TLT='TLT_FLAT' if not tflip_d[q] else 'TLT_FLIP'))
F = flags(pd.DataFrame(rows)); fy = pd.to_datetime(F.d).dt.year
lo, hi = F.ret.quantile([.01, .99]); F['rw'] = F.ret.clip(lo, hi)
print(f"\nCONFIRM SET: {len(F):,} daily bull flips on {F.tk.nunique()} panel names (book names excluded); QUIET {F.QUIET.mean():.0%}, TLT quiet {F.TQ.mean():.0%}; mean {F.ret.mean()*100:+.2f}%")
def welch(a, b): return (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
CONF = {}
for col, lab in (('QUIET', 'QUIET minus ACTIVE'), ('TQ', 'TLT quiet minus TLT flipped')):
    cells = []; pos_ = 0
    for e, a, b in ERAS:
        s = F[fy.between(a, b)]; d = s[s[col]].rw.mean() - s[~s[col]].rw.mean(); pos_ += d > 0
        cells.append(f"{e} {s[s[col]].rw.mean()*100:+.2f}% vs {s[~s[col]].rw.mean()*100:+.2f}% ({d*100:+.2f}pp)")
    t = welch(F[F[col]].rw, F[~F[col]].rw); CONF[col] = pos_ >= 2 and t >= 2
    print(f"  {lab:28s} " + ' | '.join(cells) + f" | pooled t {t:+.1f} -> {'CONFIRMS' if CONF[col] else 'does not confirm'}")
both = F.QUIET & F.TQ; print(f"  QUIET & TLT quiet vs rest: {F[both].rw.mean()*100:+.2f}% n{both.sum()} vs {F[~both].rw.mean()*100:+.2f}% n{(~both).sum()} | t {welch(F[both].rw, F[~both].rw):+.1f}")
print(f"\nADMIT (book PASS and confirm): Q {BOOK.get('Q') and CONF['QUIET']} | T {BOOK.get('T') and CONF['TQ']} | QT {BOOK.get('QT') and CONF['QUIET'] and CONF['TQ']}")
F.to_pickle('/home/claude/data772/f802.pkl')
