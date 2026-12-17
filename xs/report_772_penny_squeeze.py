"""772: Andrew's penny-squeeze read on the sub-$5 book (declared in IDEOLOGY.md before results)."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs'); sys.path.insert(0, '.')
from vector_pine import run_state_machine
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
DD = '/home/claude/data772/'; D = pd.read_pickle(DD + 'daily.pkl'); FN = json.load(open(DD + 'sec_names.json'))
SH = pd.read_pickle('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/shares689.pkl'); SH['avail'] = pd.to_datetime(SH.end) + pd.Timedelta(days=45)
SHG = {c: g.sort_values('avail') for c, g in SH.groupby('cik')}
REF = json.load(open('daily_base5_ref.json')); QS = np.linspace(0, 1, 101); K = 8; COST = 0.004; WIN = pd.Timedelta(days=183)
def score(F):
    R = [np.interp(F[f], REF['ref'][f], QS) if s > 0 else 1 - np.interp(F[f], REF['ref'][f], QS) for f, s in REF['signs'].items() if F[f] == F[f]]
    return float(np.mean(R)) if R else np.nan
rows = []
for tk, q in D.items():
    q = q[~q.index.duplicated()].dropna(subset=['close']); q = q[q.close > 0]
    if len(q) < 200: continue
    sp = q['stock splits'].fillna(0).values; ix = q.index
    fac = np.ones(len(q)); f = 1.0
    for k in range(len(q) - 1, -1, -1):
        fac[k] = f
        if sp[k] > 0: f *= sp[k]                                              # splits on day k apply to days before k
    c = q.close.values; h = q.high.values; v = q.volume.values.astype(float); ca = c * fac; va = v / fac
    reg, lev, atr, _ = run_state_machine(q.assign(datetime=ix)[['open', 'high', 'low', 'close', 'volume', 'datetime']])
    dv = pd.Series(c * v).rolling(20).median().values
    rsd = ix[(sp > 0) & (sp < 1)]
    cik = (FN.get(tk) or {}).get('cik'); g = SHG.get(cik) if cik else None
    nm_to = [pd.Timestamp(x['to']).tz_localize(None).normalize() for x in (FN.get(tk) or {}).get('former', []) if x.get('to')]
    for i in range(1, len(q) - 1):
        if not (reg[i] == 1 and reg[i - 1] != 1) or ix[i] < pd.Timestamp('2019-01-01'): continue
        if not (ca[i] < 5 and dv[i] >= 5e5): continue
        j = next((k for k in range(i + 1, len(q)) if reg[k] == -1), None)
        if j is None: continue
        s = np.nan
        if g is not None:
            gg = g[g.avail <= ix[i]]
            if len(gg): s = float(gg.val.iloc[-1])
        F = dict(ATRP=atr[i] / c[i], F11=(c[i] - lev[i]) / c[i] if lev[i] == lev[i] else np.nan,
                 LTURN=np.log(max(va[i] / s, 1e-9)) if s == s and s > 0 else np.nan, LMC=np.log(ca[i] * s) if s == s and s > 0 else np.nan)
        d = ix[i]
        rows.append(dict(tk=tk, d=d, x=ix[j], px=ca[i], ret=c[j] / c[i] - 1 - COST, peak=h[i + 1:j + 1].max() / c[i] - 1, sc=score(F), LTURN=F['LTURN'],
                         NAME=any(d - WIN <= t <= d for t in nm_to), RSPLIT=any(d - WIN < t <= d for t in rsd), SUB1=ca[i] < 1))
A = pd.DataFrame(rows); A['era'] = pd.cut(A.d.dt.year, [2018, 2021, 2023, 2026], labels=['19-21', '22-23', '24-26'])
G = A[A.sc >= REF['cut']].copy(); lo, hi = G.ret.quantile([.01, .99]); G['rw'] = G.ret.clip(lo, hi)
print(f"gated sub-$5 flips {len(A):,} ({A.tk.nunique()} names), group (score >= cut) {len(G):,}; NAME {A.NAME.sum()} / RSPLIT {A.RSPLIT.sum()} / SUB1 {A.SUB1.sum()} in gated, {G.NAME.sum()} / {G.RSPLIT.sum()} / {G.SUB1.sum()} in group")
def st(x):
    if len(x) == 0: return 'n 0'
    e = ' '.join(f"{k} {x[x.era == k].ret.mean():+.1%}({(x.era == k).sum()})" for k in ['19-21', '22-23', '24-26'])
    return f"n {len(x):4d} mean {x.ret.mean():+6.1%} med {x.ret.median():+6.1%} win {(x.ret > 0).mean():.0%} P(pk>=100%) {(x.peak >= 1).mean():5.1%} P(pk>=400%) {(x.peak >= 4).mean():4.1%} | {e}"
for nm, S in (('GROUP (the book\'s flips)', G), ('ALL gated sub-$5 flips', A)):
    print(f"\n{nm}"); print(f"  all        {st(S)}")
    for X in ('NAME', 'RSPLIT', 'SUB1'):
        print(f"  {X:6s} yes {st(S[S[X]])}"); print(f"  {X:6s} no  {st(S[~S[X]])}")
    if nm.startswith('GROUP'):
        t = G.dropna(subset=['LTURN']).copy(); t['rot'] = pd.qcut(t.LTURN, 3, labels=['low', 'mid', 'high'])
        for k in ['low', 'mid', 'high']: print(f"  ROT {k:4s}   {st(t[t.rot == k])}")
bd = pd.bdate_range('2019-01-01', A.x.max())
def book(skip=None, first=None):
    T = G if skip is None else G[~G[skip]]
    T = T.assign(pr=(~T[first]).astype(int) if first else 0).sort_values(['d', 'pr', 'sc'], ascending=[True, True, False])
    op = []; pnl = {}; n = 0
    for d, x, r in zip(T.d, T.x, T.rw):
        op = [o for o in op if o > d]
        if len(op) >= K: continue
        op.append(x); n += 1; pnl[x] = pnl.get(x, 0) + r / K
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:12s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
rb, nb = book(); print('\nBOOKS (8 slots, score order, booked at exit)'); print(fmt('BASE', rb, nb))
for X in ('NAME', 'RSPLIT', 'SUB1'):
    for kind, kw in (('SKIP', dict(skip=X)), ('FIRST', dict(first=X))):
        r, n = book(**kw); ok, ne, p = verdict(r, rb, bd); print(fmt(f'{kind}_{X}', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
A.to_pickle(DD + 'flips772.pkl')
