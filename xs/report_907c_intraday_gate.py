"""907 H6 (intraday parents, 2024-26) and the declared 15m size gate on the live book (tree score A). Run from the repo root."""
import sys, numpy as np, pandas as pd, warnings, statsmodels.api as sm
from scipy import stats
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
F1 = pd.read_pickle('/home/claude/data907/out/flips907.pkl')['F1']; F1 = F1[F1.mfe_atr.notna()].copy(); F1['y'] = F1.mfe_atr.clip(lower=0)
F1['A'] = (F1.NQ_st == 1).astype(int) + (F1.ES_st == 1) + (F1.sec_st == 1) + (F1.own_st == 1)
# ---- H6 intraday parents
def st_at(sym, rule):
    x = pd.read_parquet(f'/home/claude/data907/bars/{sym}_1h.parquet')
    if rule == '4h': x = x.resample('4h', offset='2h').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna(subset=['close'])
    regs, lv, atr, fl = run_state_machine(x[['high', 'low', 'close']]); dur = pd.Timedelta('1h' if rule == '1h' else '4h')
    return pd.DataFrame({'t': (x.index + dur).astype('datetime64[ns]'), 'st': regs}).sort_values('t')
G = F1[F1.entry >= '2024-02-15'].sort_values('entry').copy(); G['entry'] = G.entry.astype('datetime64[ns]')
for sym, nm in (('NQ_F', 'NQ'), ('ES_F', 'ES')):
    for rule in ('1h', '4h'):
        S = st_at(sym, rule).rename(columns={'st': f'{nm}{rule}'}); G = pd.merge_asof(G, S, left_on='entry', right_on='t', direction='backward').drop(columns='t')
G['AI'] = (G.NQ1h == 1).astype(int) + (G.ES1h == 1) + (G.NQ4h == 1) + (G.ES4h == 1); G['mon'] = G.entry.dt.strftime('%Y-%m'); mid = pd.Timestamp('2025-06-01')
def sp_t(D, x):
    D = D[[x, 'y', 'mon']].dropna(); D = D.assign(ry=D.y.rank(pct=True), rx=D[x].rank(pct=True))
    r = sm.OLS(D.ry, sm.add_constant(D.rx)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(D.mon)[0]}); return stats.spearmanr(D[x], D.y)[0], r.tvalues['rx'], len(D)
print('H6 intraday parents (NQ / ES 1h and 4h vector states at the flip, last closed bar), flips 2024-02 .. 2026-10')
for tr in ('15m', '1h'):
    D = G[G.track == tr]
    print(f'  {tr}: n {len(D)} | AI: ' + ' | '.join(f"{a}: n {int((D.AI == a).sum())} med {D[D.AI == a].y.median():.2f} mean {D[D.AI == a].y.mean():.2f} reach2 {(D[D.AI == a].y >= 2).mean():.0%}" for a in range(5)))
    for x in ('AI', 'NQ1h', 'NQ4h', 'ES1h', 'ES4h', 'A'):
        r, t, n = sp_t(D, x); r1 = sp_t(D[D.entry < mid], x)[0]; r2 = sp_t(D[D.entry >= mid], x)[0]
        print(f"     {x:5s} Spearman {r:+.3f} t {t:5.2f} | halves {r1:+.3f} / {r2:+.3f}")
# ---- declared size gate: tree score on the live book (905 harness)
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
C = C.merge(F1[['tk', 'entry', 'h1', 'A', 'TNX_st', 'CL_st']].drop_duplicates(['tk', 'entry', 'h1']), on=['tk', 'entry', 'h1'], how='left'); print('book rows', len(C))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:40s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
def era_stats(r):
    return ' | '.join(f"{e} Sh {mstats(r[(r.index.year >= a) & (r.index.year <= b)])[0]:.2f} DD {mstats(r[(r.index.year >= a) & (r.index.year <= b)])[2]:.1%}" for e, (a, b) in E3)
base, nb = book(); print('\nSIZE GATE on the live book (6 slots, ratio order; gated trades at 0.5x, rest of the slot in cash)'); print(fmt('LIVE', base, nb) + ' || ' + era_stats(base))
for nm, mask in (('tree A <= 1 at 0.5x, 15m track (declared)', (C.A <= 1) & ~C.h1), ('tree A <= 1 at 0.5x, both tracks (declared)', C.A <= 1),
                 ('tree A <= 2 at 0.5x, 15m track (extra)', (C.A <= 2) & ~C.h1)):
    w = np.where(mask.fillna(False).values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd)
    print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'} || " + era_stats(r))
