"""777: sector peers above the vector x correlation; per-sector and per-stock reads (declared in IDEOLOGY.md before results)."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N, clean
from report_713_dealer_learner import naive
from vector_pine import run_state_machine
RAW = pd.read_pickle(SP + 'daily660.pkl'); SEC = json.load(open(SP + 'sectors667.json'))
S6 = pd.read_pickle('/home/claude/data772/s776.pkl')                 # 776 taken trades with every read + GRADE
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
BULL, RET = {}, {}
for tk, q in RAW.items():
    if tk not in SEC: continue
    q = clean(q); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()].dropna(subset=['close'])
    if len(q) < 300: continue
    BULL[tk] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float)
    RET[tk] = q.close.pct_change()
B = pd.DataFrame(BULL).sort_index(); RT = pd.DataFrame(RET).reindex(B.index); B = B.where(RT.notna())
print(f"777 panel: {B.shape[1]} names with sectors, {B.index.min().date()} -> {B.index.max().date()}")
secs = pd.Series({t: SEC[t] for t in B.columns}); PEERS, CORR = {}, {}
for tk in sorted(C.tk.unique()):
    s = SEC.get(tk); pe = [t for t in secs[secs == s].index if t != tk]
    PEERS[tk] = B[pe].mean(axis=1).where(B[pe].notna().sum(axis=1) >= 5)
    ew = RT[pe].mean(axis=1); CORR[tk] = RT[tk].rolling(60).corr(ew) if tk in RT else pd.Series(np.nan, index=B.index)
def at_prior(D, tks, ts):
    out = np.full(len(tks), np.nan); ix = B.index.values
    k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    for i, (tk, kk) in enumerate(zip(tks, k)):
        if kk >= 0 and tk in D: out[i] = D[tk].values[kk]
    return out
for X in (C, S6):
    X['PEERS'] = at_prior(PEERS, X.tk.values, X.entry.values); X['CORR'] = at_prior(CORR, X.tk.values, X.entry.values); X['SECTOR'] = X.tk.map(SEC)
tr = C[C.entry.dt.year <= 2021]; q1, q2 = tr.PEERS.quantile([1 / 3, 2 / 3]); cm = tr.CORR.median()
print(f"cuts (2019-21 candidates): PEERS terciles {q1:.0%} / {q2:.0%}, CORR median {cm:.2f}; peers share bull now ranges {C.PEERS.min():.0%}-{C.PEERS.max():.0%}")
ERAS = [('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]
def cell(x): return f"{x.ret.mean():+.2%} w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
for nm, X in (('CANDIDATES', C), ('TAKEN', S6)):
    yr = X.entry.dt.year; hi, lo = X.PEERS >= q2, X.PEERS <= q1; hc, lc = X.CORR >= cm, X.CORR < cm
    print(f"\n=== {nm} ({len(X)}) ===")
    print(f"  PEERS top tercile {cell(X[hi])} | mid {cell(X[~hi & ~lo & X.PEERS.notna()])} | bottom {cell(X[lo])}")
    for en, a, b in ERAS:
        e = (yr >= a) & (yr <= b)
        print(f"   {en}: top {cell(X[e & hi])} | bottom {cell(X[e & lo])} -> {X[e & hi].ret.mean() - X[e & lo].ret.mean():+.2%}"
              f" || high-CORR top-bottom {X[e & hi & hc].ret.mean() - X[e & lo & hc].ret.mean():+.2%} (n {int((e & hi & hc).sum())}/{int((e & lo & hc).sum())})"
              f" | low-CORR {X[e & hi & lc].ret.mean() - X[e & lo & lc].ret.mean():+.2%} (n {int((e & hi & lc).sum())}/{int((e & lo & lc).sum())})")
    print(f"  all eras: high-CORR top-bottom {X[hi & hc].ret.mean() - X[lo & hc].ret.mean():+.2%} | low-CORR {X[hi & lc].ret.mean() - X[lo & lc].ret.mean():+.2%} | CORR high {cell(X[hc])} vs low {cell(X[lc])}")
print('\n=== PER SECTOR (taken trades): n, mean, grade 2-4 minus 0-1, and on-minus-off of the weight-2 reads ===')
SS = {}
for s, X in S6.groupby('SECTOR'):
    d = lambda c: X[X[c] == 1].ret.mean() - X[X[c] == 0].ret.mean()
    g = X[X.GRADE >= 2].ret.mean() - X[X.GRADE <= 1].ret.mean(); pk = X[X.PEERS >= q2].ret.mean() - X[X.PEERS <= q1].ret.mean()
    SS[s] = dict(n=len(X), mean=round(X.ret.mean() * 100, 2), win=round((X.ret > 0).mean() * 100), grade=round(g * 100, 2), peers=round(pk * 100, 2),
                 **{c: round(d(c) * 100, 2) for c in ('DISPLOW', 'HYIEF', 'GROWTHOK', 'BONDW')}, names=sorted(X.tk.unique()))
    print(f"  {s:24s} n {len(X):4d} mean {X.ret.mean():+.2%} win {(X.ret > 0).mean():.0%} | grade {g:+.2%} | peers top-bottom {pk:+.2%} | disp {d('DISPLOW'):+.2%} credit {d('HYIEF'):+.2%} growth {d('GROWTHOK'):+.2%} 10y {d('BONDW'):+.2%} | {len(X.tk.unique())} names")
print('\n=== PER STOCK (taken trades; candidates in brackets) ===')
ST = {}
for tk in sorted(C.tk.unique()):
    X = S6[S6.tk == tk]; Y = C[C.tk == tk]
    if not len(Y): continue
    g24, g01 = X[X.GRADE >= 2].ret, X[X.GRADE <= 1].ret
    ST[tk] = dict(sector=SEC.get(tk), n=len(X), mean=round(X.ret.mean() * 100, 2) if len(X) else None, win=round((X.ret > 0).mean() * 100) if len(X) else None,
                  med=round(X.ret.median() * 100, 2) if len(X) else None, best10=round(X.ret[X.ret >= X.ret.quantile(.9)].mean() * 100, 2) if len(X) >= 10 else None,
                  g24=[round(g24.mean() * 100, 2), len(g24)] if len(g24) else None, g01=[round(g01.mean() * 100, 2), len(g01)] if len(g01) else None,
                  n24=int((X.entry.dt.year >= 2024).sum()), mean24=round(X[X.entry.dt.year >= 2024].ret.mean() * 100, 2) if (X.entry.dt.year >= 2024).any() else None,
                  cand_n=len(Y), cand_mean=round(Y.ret.mean() * 100, 2), corr=round(float(CORR[tk].dropna().iloc[-1]), 2) if CORR[tk].notna().any() else None)
w = sorted(ST.items(), key=lambda kv: -(kv[1]['mean'] or -9))
for tk, v in w[:6] + [('...', None)] + w[-6:]:
    if v is None: print('   ...'); continue
    print(f"  {tk:5s} {v['sector'][:18]:18s} taken n {v['n']:3d} mean {v['mean']:+.2f}% win {v['win']}% | grade 2-4 {v['g24']} vs 0-1 {v['g01']} | 2024-26 n {v['n24']} {v['mean24']} | corr now {v['corr']}")
json.dump(dict(cuts=dict(peers=[round(q1, 3), round(q2, 3)], corr=round(cm, 3)), sectors=SS, stocks=ST), open('/home/claude/data772/s777.json', 'w'), indent=1, default=float)
pd.to_pickle(dict(PEERS=pd.DataFrame(PEERS), CORR=pd.DataFrame(CORR), B=B), '/home/claude/data772/r777.pkl')
