"""779: flip grade (ATRP, flip-bar volume, HAR, Yang-Zhang) backtested on its own (declared in IDEOLOGY.md before results). -> live_data/flipgrade_stats.json"""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import clean, N
from report_713_dealer_learner import naive, yclose
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
from vector_pine import run_state_machine
RAW = pd.read_pickle(SP + 'daily660.pkl'); R = pd.read_pickle(SP + 'r757.pkl')['R'].copy(); HC = json.load(open('xs/HOLDOUT_669_frozen.json'))['har_coef']
q = clean(RAW['SPY']); q.index = naive(q.index).normalize(); q = q[~q.index.duplicated()]
R['SPYBULL'] = pd.Series(np.asarray(run_state_machine(q[['open', 'high', 'low', 'close']].assign(datetime=q.index))[0]) == 1, index=q.index).astype(float).reindex(R.index)
vx = yclose('^VIX'); vx.index = naive(vx.index).normalize(); R['VIXCALM'] = (vx <= vx.rolling(20).mean()).astype(float).reindex(R.index).ffill()
R['GRADE'] = R[['SPYBULL', 'VIXCALM']].sum(axis=1) + (1 - R.GROWTH) + (1 - R.INFLRISK)
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
def har_x(z):
    gk = (0.5 * np.log(z.high / z.low) ** 2 - (2 * np.log(2) - 1) * np.log(z.close / z.open) ** 2).clip(lower=1e-8)
    f = np.exp(HC['const'] + HC['d1'] * np.log(np.sqrt(gk)) + HC['w5'] * np.log(np.sqrt(gk.rolling(5).mean())) + HC['m22'] * np.log(np.sqrt(gk.rolling(22).mean())))
    return f / np.sqrt(gk.rolling(22).mean())
def yang_zhang(z, n=22):
    o = np.log(z.open / z.close.shift(1)); c = np.log(z.close / z.open); rs = np.log(z.high / z.close) * np.log(z.high / z.open) + np.log(z.low / z.close) * np.log(z.low / z.open)
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    return np.sqrt((o.rolling(n).var() + k * c.rolling(n).var() + (1 - k) * rs.rolling(n).mean()) * 252)
def prior(s, ts):
    ix = s.index.values; k = np.searchsorted(ix, pd.DatetimeIndex(ts).normalize().values, side='left') - 1
    return np.where(k >= 0, s.values[np.clip(k, 0, None)], np.nan)
C['HARX'] = np.nan; C['YZ'] = np.nan
for tk, g in C.groupby('tk'):
    if tk not in RAW: continue
    z = clean(RAW[tk]); z.index = naive(z.index).normalize(); z = z[~z.index.duplicated()]
    C.loc[g.index, 'HARX'] = prior(har_x(z), g.entry.values); C.loc[g.index, 'YZ'] = prior(yang_zhang(z), g.entry.values)
C['MG'] = prior(R['GRADE'].dropna(), C.entry.values); C['GB'] = np.select([C.MG <= 1, C.MG == 2, C.MG >= 3], ['0-1', '2', '3-4'], 'na')
tr = C[C.entry.dt.year <= 2021]; PARTS = ['ATRP15', 'RVOL15', 'HARX', 'YZ']; SIDE = {}
for f in PARTS:
    md = float(tr[f].median()); hi, lo = tr[tr[f] > md].ret.mean(), tr[tr[f] <= md].ret.mean(); SIDE[f] = dict(median=md, fav='high' if hi > lo else 'low', hi=round(hi * 100, 3), lo=round(lo * 100, 3))
    C['P_' + f] = np.where(C[f].isna(), np.nan, ((C[f] > md) if hi > lo else (C[f] <= md)).astype(float))
C['FG'] = C[['P_' + f for f in PARTS]].sum(axis=1, min_count=4)
print(f"779: {len(C)} candidates; favourable sides from 2019-21: " + '; '.join(f"{f} {v['fav']} (median {v['median']:.4g}: high {v['hi']:+.2f}% vs low {v['lo']:+.2f}%)" for f, v in SIDE.items()))
yr = C.entry.dt.year; ERAS = (('19-21 train', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
def st(x): return f"{x.ret.mean():+.2%} w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
for f in PARTS:
    print(f"  {f:7s} favourable minus other: " + ' / '.join(f"{en} {C[(C['P_' + f] == 1) & yr.between(a, b)].ret.mean() - C[(C['P_' + f] == 0) & yr.between(a, b)].ret.mean():+.2%}" for en, a, b in ERAS))
# taken trades (live allocation)
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(C), bool)
for j in order:
    e = C.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.exit.values[j]); took[j] = True
C['TOOK'] = took
for nm, X in (('CANDIDATES', C), ('TAKEN', C[C.TOOK])):
    xy = X.entry.dt.year; print(f"\n  {nm} by flip grade:")
    for g in range(5):
        print(f"   FG {g}: all {st(X[X.FG == g])} | " + ' | '.join(f"{en} {st(X[(X.FG == g) & xy.between(a, b)])}" for en, a, b in ERAS))
    hi, lo = X.FG >= 3, X.FG <= 1
    print('   3-4 minus 0-1: ' + ' / '.join(f"{en} {X[hi & xy.between(a, b)].ret.mean() - X[lo & xy.between(a, b)].ret.mean():+.2%}" for en, a, b in ERAS))
print('\n  TAKEN: market grade bucket x flip grade (mean, n)')
X = C[C.TOOK]
for gb in ('0-1', '2', '3-4'): print(f"   market {gb:3s}: " + ' | '.join(f"FG{g} {X[(X.GB == gb) & (X.FG == g)].ret.mean():+.2%} ({int(((X.GB == gb) & (X.FG == g)).sum())})" for g in range(5)))
# ---- book variants (6 slots, booked at exit day, 718/740 book stats)
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(key, skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry'] + key[0], ascending=[True] + key[1], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:16s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book([['RATIO', 'h1', 'tk'], [False, True, True]]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio)', base, nb))
for nm, key, sk in (('FIRST flip grade', [['FG', 'RATIO', 'h1', 'tk'], [False, False, True, True]], None), ('SKIP flip 0-1', [['RATIO', 'h1', 'tk'], [False, True, True]], (C.FG <= 1).values)):
    r, n = book(key, sk); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
# ---- stats for the note
S6 = C[C.TOOK]
out = dict(parts=PARTS, sides=SIDE, har_coef=HC,
           fg={str(g): dict(n=int((C.FG == g).sum()), won=int(((C.FG == g) & (C.ret > 0)).sum()), mean=round(float(C[C.FG == g].ret.mean()) * 100, 2),
                            mean24=round(float(C[(C.FG == g) & (yr >= 2024)].ret.mean()) * 100, 2), n24=int(((C.FG == g) & (yr >= 2024)).sum())) for g in range(5)},
           cross={f"{gb}|{g}": dict(n=int(((C.GB == gb) & (C.FG == g)).sum()), won=int(((C.GB == gb) & (C.FG == g) & (C.ret > 0)).sum()), mean=round(float(C[(C.GB == gb) & (C.FG == g)].ret.mean()) * 100, 2))
                  for gb in ('0-1', '2', '3-4') for g in range(5)},
           stock_grade={f"{tk}|{gb}": dict(n=len(x), won=int((x.ret > 0).sum()), mean=round(float(x.ret.mean()) * 100, 2), best10=round(float(x.ret[x.ret >= x.ret.quantile(.9)].mean()) * 100, 2) if len(x) >= 10 else None)
                        for (tk, gb), x in C[C.GB != 'na'].groupby(['tk', 'GB'])})
json.dump(out, open('/home/claude/wt_main/live_data/flipgrade_stats.json', 'w'), indent=0, default=float); print('-> live_data/flipgrade_stats.json')
# ---- Dec 17 2026: flip-only note stats (taken trades = the book's signals; per-stock from candidates for n)
def st2(x):
    r = x.ret
    return None if not len(r) else dict(n=int(len(r)), win=round(float((r > 0).mean()) * 100), mean=round(float(r.mean()) * 100, 2), avg_win=round(float(r[r > 0].mean()) * 100, 2),
                                        avg_loss=round(float(r[r <= 0].mean()) * 100, 2), best10=round(float(r[r >= r.quantile(.9)].mean()) * 100, 2) if len(r) >= 10 else None)
S6 = C[C.TOOK]; y6 = S6.entry.dt.year
out['fg_taken'] = {str(g): dict(all=st2(S6[S6.FG == g]), r24=st2(S6[(S6.FG == g) & (y6 >= 2024)])) for g in range(5)}
out['part_stats'] = {}
for f in PARTS:
    on, off = S6[S6['P_' + f] == 1], S6[S6['P_' + f] == 0]; on24, off24 = on[on.entry.dt.year >= 2024], off[off.entry.dt.year >= 2024]
    out['part_stats'][f] = dict(on=st2(on), off=st2(off), on24=st2(on24), off24=st2(off24))
out['stock_fg'] = {f"{tk}|{int(g)}": st2(x) for (tk, g), x in C.dropna(subset=['FG']).groupby(['tk', 'FG'])}
out['stock_all'] = {tk: st2(x) for tk, x in C.groupby('tk')}
json.dump(out, open('/home/claude/wt_main/live_data/flipgrade_stats.json', 'w'), indent=0, default=float); print('-> flipgrade_stats.json + fg_taken / part_stats / stock_fg')
for f in PARTS: print(f, out['part_stats'][f]['on']['mean'], out['part_stats'][f]['off']['mean'], out['part_stats'][f]['on24']['mean'], out['part_stats'][f]['off24']['mean'])
