"""Report 667 (declared in IDEOLOGY.md 667)."""
import sys, json, re, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/'
RAW = pd.read_pickle(SP + 'daily660.pkl'); REG, LV, ATR, CL, VO = pd.read_pickle(SP + 'panel660.pkl'); E0 = pd.read_pickle(SP + 'e663.pkl'); SEC = json.load(open(SP + 'sectors667.json'))
idx = CL.index; spl = lambda ix: np.where((ix.year >= 2019) & (ix.year <= 2021), 'train', 'test')
alive = REG.notna(); B = ((REG == 1) & alive).sum(1) / alive.sum(1).replace(0, np.nan)
RET = CL.pct_change(); spyr = RET['SPY']
# ---------- flip-level features
r252 = CL / CL.shift(252) - 1; r42 = CL / CL.shift(42) - 1; tb = (np.sign(r252) != np.sign(r42)).astype(float).where(r252.notna() & r42.notna())
disag = tb.rolling(252, min_periods=150).mean(); nh = (CL / CL.rolling(252, min_periods=200).max()); nhr = nh.rank(axis=1, pct=True)
mx = RET.rolling(21).max()
beta = RET.rolling(63).cov(spyr).div(spyr.rolling(63).var(), axis=0); ivol = (RET - beta.mul(spyr, axis=0)).rolling(63).std()
secs = pd.Series({t: SEC.get(t) for t in CL.columns}); IU, IB = {}, {}
for s in secs.dropna().unique():
    cols = secs.index[secs == s]; ix_ = (1 + RET[cols].mean(1).fillna(0)).cumprod(); IU[s] = (ix_ > ix_.rolling(100).mean()).astype(float); IB[s] = ((REG[cols] == 1) & alive[cols]).sum(1) / alive[cols].sum(1).replace(0, np.nan)
def g(M, t, d):
    try: return M.at[d, t]
    except KeyError: return np.nan
E = E0.copy(); E['d'] = E.t.dt.normalize()
E['TB'] = [g(tb, t, d) for t, d in zip(E.tk, E.d)]; E['DISAG'] = [g(disag, t, d) for t, d in zip(E.tk, E.d)]; E['W52'] = [g(nhr, t, d) for t, d in zip(E.tk, E.d)]
E['MAX'] = [g(mx, t, d) for t, d in zip(E.tk, E.d)]; E['IVOL'] = [g(ivol, t, d) for t, d in zip(E.tk, E.d)]
E['IND_UP'] = [IU[secs[t]].get(d, np.nan) if secs.get(t) in IU else np.nan for t, d in zip(E.tk, E.d)]; E['IND_B'] = [IB[secs[t]].get(d, np.nan) if secs.get(t) in IB else np.nan for t, d in zip(E.tk, E.d)]
E.to_pickle(SP + 'e667.pkl')
def tcl(A, Bq, c):
    m1, m0 = A[c].mean(), Bq[c].mean(); gg = pd.concat([A.assign(s=1), Bq.assign(s=-1)]).groupby('mon').apply(lambda x: pd.Series(dict(sa=(x[c][x.s == 1] - m1).sum(), sb=(x[c][x.s == -1] - m0).sum())))
    se = np.sqrt(((gg.sa / len(A) - gg.sb / len(Bq)) ** 2).sum()); return (m1 - m0) / se if se > 0 else np.nan
print('=== FLIP-LEVEL (vector-exit R and peak PK, both in flip ATR); top minus bottom unless stated')
for setn, S0 in (('HV', E[E.hv]), ('ALL', E)):
    print(f'-- {setn} (n {len(S0)})')
    for f, kind, hyp in (('TB', 'bin', -1), ('DISAG', 'ter', -1), ('IND_UP', 'bin', 1), ('IND_B', 'ter', 1), ('W52', 'ter', 1), ('MAX', 'dec', -1), ('IVOL', 'dec', -1)):
        S = S0.dropna(subset=[f]); cells = []; diffs = {}
        for sp in ('train', 'test'):
            z = S[S.split == sp]
            if kind == 'bin': A, Bq = z[z[f] == 1], z[z[f] == 0]
            elif kind == 'ter': q = S[S.split == 'train'][f].quantile([1 / 3, 2 / 3]).values; A, Bq = z[z[f] >= q[1]], z[z[f] <= q[0]]
            else: q = S[S.split == 'train'][f].quantile(.9); A, Bq = z[z[f] >= q], z[z[f] < q]
            if len(A) < 15 or len(Bq) < 15: cells.append(f'{sp} n {len(A)}/{len(Bq)}'); continue
            tR = tcl(A, Bq, 'R'); diffs[sp] = (A.R.mean() - Bq.R.mean(), tR)
            cells.append(f"{sp}: R {A.R.mean():+.2f} v {Bq.R.mean():+.2f} [t {tR:+.1f}] PK {A.PK.mean():.2f} v {Bq.PK.mean():.2f} (n {len(A)}/{len(Bq)})")
        ok = len(diffs) == 2 and np.sign(diffs['train'][0]) == np.sign(diffs['test'][0]) and abs(diffs['test'][1]) >= 3
        print(f'   {f:6s} (hyp {"+" if hyp>0 else "-"}) ' + ' || '.join(cells) + f'  PASS={ok}')
# ---------- book tests (HV)
H = E[E.hv].copy(); OP = pd.DataFrame({t: RAW[t].open for t in H.tk.unique()}); OP.index = pd.to_datetime(OP.index).tz_localize(None) if getattr(OP.index, 'tz', None) else pd.to_datetime(OP.index); OP = OP.reindex(idx)
H['ent'] = [idx[min(idx.get_loc(d) + 1, len(idx) - 1)] for d in H.d]; H['m1'] = (B / B[(B.index.year >= 2019) & (B.index.year <= 2021)].mean()).reindex(H.d).values
trn = H[H.split == 'train']
for nm, col in (('m2H', 'HARF'), ('m2G', 'GJRF'), ('m2A', 'atrp')): H[nm] = (trn[col].median() / H[col]).values
for c in ('m1', 'm2H', 'm2G', 'm2A'): H[c] = H[c].clip(.25, 2).fillna(1)
def book(m, cost=0.0015, w0=0.10, cap=1.5):
    byent = {}; [byent.setdefault(d, []).append(k) for k, d in zip(range(len(H)), H.ent)]
    cash, pos, eq = 1.0, {}, []; tks = H.tk.values; exits = H.exit.values; mm = np.asarray(m)
    for d in idx[(idx >= '2017-06-01')]:
        for k in list(pos):
            p = pos[k]; c = CL.at[d, p['tk']]
            if pd.Timestamp(exits[k]) == d: o = OP.at[d, p['tk']]; cash += p['v'] * (o / p['last']) * (1 - cost); del pos[k]; continue
            if c == c: p['v'] *= c / p['last']; p['last'] = c
        E_ = cash + sum(p['v'] for p in pos.values())
        for k in byent.get(d, []):
            o = OP.at[d, tks[k]]
            if not o == o or o <= 0: continue
            gross = sum(p['v'] for p in pos.values()) / E_; w = min(w0 * mm[k], cap - gross)
            if w <= 0: continue
            v = E_ * w; cash -= v; c = CL.at[d, tks[k]]; pos[k] = dict(tk=tks[k], v=v * (1 - cost) * (c / o if c == c else 1), last=c if c == c else o)
        eq.append((d, cash + sum(p['v'] for p in pos.values()), sum(p['v'] for p in pos.values())))
    s = pd.DataFrame(eq, columns=['d', 'equity', 'gross']).set_index('d'); s['gross'] /= s.equity; return s
def st(s, sel):
    r = s.equity.pct_change().fillna(0)[sel]; e = (1 + r).cumprod(); yrs = len(r) / 252
    return (e.iloc[-1] ** (1 / yrs) - 1) * 100, (e / e.cummax() - 1).min() * 100, r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan, s.gross[sel].mean()
def show(nm, s):
    ix_ = s.index; out = []
    for lab, sel in (('train', (ix_.year >= 2019) & (ix_.year <= 2021)), ('test', ~((ix_.year >= 2019) & (ix_.year <= 2021))), ('18', ix_.year <= 2018), ('22-23', (ix_.year >= 2022) & (ix_.year <= 2023)), ('24-26', ix_.year >= 2024)):
        c, dd, sh, gr = st(s, sel); out.append((lab, c, dd, sh, gr))
    print(f'   {nm:10s} ' + ' | '.join(f"{l} CAGR {c:+.1f}% DD {dd:.0f}% Sh {sh:.2f} gross {gr:.2f}" for l, c, dd, sh, gr in out)); return {l: sh for l, c, dd, sh, gr in out}
print('\n=== BOOK (HV flips; 10% base weight, gross cap 150%, 15bp/side)')
R_ = {'BASE': show('BASE', book(np.ones(len(H))))}
for nm in ('m1', 'm2H', 'm2G', 'm2A'): R_[nm] = show({'m1': 'L1 breadth', 'm2H': 'L2 HAR', 'm2G': 'L2 GJR', 'm2A': 'L2 ATR'}[nm], book(H[nm].values))
rng = np.random.default_rng(3); bser = (B / B[(B.index.year >= 2019) & (B.index.year <= 2021)].mean()).clip(.25, 2)
plc = []
for s_ in range(20):
    perm = pd.Series(rng.permutation(bser.dropna().values), index=bser.dropna().index); plc.append(show(f'L1 plac{s_}', book(perm.reindex(H.d).fillna(1).values)) if s_ < 3 else None)
pl = [p for p in plc if p]; print(f'   L1 placebo (3 shown) mean test Sharpe {np.mean([p["test"] for p in pl]):.2f}')
p1 = R_['m1']['train'] > R_['BASE']['train'] and R_['m1']['test'] > R_['BASE']['test'] and sum(R_['m1'][e] > R_['BASE'][e] for e in ('18', 'train', '22-23', '24-26')) >= 3 and R_['m1']['test'] > np.mean([p['test'] for p in pl])
p2 = any(R_[k]['train'] > R_['m2A']['train'] and R_[k]['test'] > R_['m2A']['test'] and R_[k]['train'] > R_['BASE']['train'] and R_[k]['test'] > R_['BASE']['test'] for k in ('m2H', 'm2G'))
print(f'PASS L1 {p1} | PASS L2 {p2}')
# ---------- stats
txt = open('IDEOLOGY.md').read(); N = len(re.findall(r'\[t [+-]?\d', txt)) + len(re.findall(r'\(t [+-]?\d', txt)) + len(re.findall(r'z [+-]?\d', txt))
print(f'\n=== STATS: ~{N} t/z statistics in the ledger; expected max |t| under the null ~ sqrt(2 ln N) = {np.sqrt(2*np.log(N)):.2f} (sqrt(2 ln 2N) for two-sided {np.sqrt(2*np.log(2*N)):.2f})')
