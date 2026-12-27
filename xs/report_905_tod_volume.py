"""905: time-of-day relative volume (same slot, prior 20 sessions) and cumulative relative volume vs the current RVOL15, grouped by volatility; size gate on the book. Declared in IDEOLOGY.md first."""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
print(f'905: {len(C):,} candidates {C.entry.min():%Y-%m-%d} .. {C.entry.max():%Y-%m-%d}, {C.tk.nunique()} names, 1h track {C.h1.mean():.0%}', flush=True)
C['RVT'] = np.nan; C['RVC'] = np.nan; C['RRT'] = np.nan
for tk, g in C.groupby('tk'):
    fs = sorted(glob.glob(f'/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/{tk}_15m_*.parquet'))
    if not fs: continue
    x = pd.read_parquet(fs[-1]); x['t'] = pd.to_datetime(x.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    x = x.drop_duplicates('t').set_index('t').sort_index(); m = x.index.hour * 60 + x.index.minute; x = x[(m >= 240) & (m <= 945)]   # 04:00 .. 15:45 bar opens: premarket flips (09:30 entries) have a 09:15 flip bar
    x['d'] = x.index.normalize(); x['s'] = (x.index.hour * 60 + x.index.minute - 240) // 15; x['rng'] = (x.high - x.low) / x.close
    V = x.pivot_table(index='d', columns='s', values='volume', aggfunc='sum'); RG = x.pivot_table(index='d', columns='s', values='rng', aggfunc='mean')
    MED = V.rolling(20, min_periods=10).median().shift(1); CV = V.fillna(0).cumsum(axis=1).where(V.notna()); CMED = CV.rolling(20, min_periods=10).median().shift(1)
    RMED = RG.rolling(20, min_periods=10).median().shift(1)
    bo = g.entry - pd.Timedelta('15min'); d = bo.dt.normalize(); s = ((bo.dt.hour * 60 + bo.dt.minute - 240) // 15).astype(int)
    def look(A, B):
        out = []
        for dd, ss in zip(d, s):
            try: a, b = A.at[dd, ss], B.at[dd, ss]; out.append(a / b if b and b > 0 else np.nan)
            except KeyError: out.append(np.nan)
        return out
    C.loc[g.index, 'RVT'] = look(V, MED); C.loc[g.index, 'RVC'] = look(CV, CMED); C.loc[g.index, 'RRT'] = look(RG, RMED)
print(f"coverage: RVT {C.RVT.notna().mean():.1%}, RVC {C.RVC.notna().mean():.1%} | medians: RVOL15 {C.RVOL15.median():.2f}, RVT {C.RVT.median():.2f}, RVC {C.RVC.median():.2f} | "
      f"corr(log): RVOL15-RVT {np.log(C.RVOL15).corr(np.log(C.RVT)):+.2f}, RVT-RVC {np.log(C.RVT).corr(np.log(C.RVC)):+.2f}, RVT-ATRP15 {np.log(C.RVT).corr(np.log(C.ATRP15)):+.2f}, RVC-ATRP15 {np.log(C.RVC).corr(np.log(C.ATRP15)):+.2f}", flush=True)
# ---- taken trades (live allocation, same as 779)
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(C), bool)
for j in order:
    e = C.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.exit.values[j]); took[j] = True
C['TOOK'] = took; yr = C.entry.dt.year; tr = C[yr <= 2021]
ERAS = (('19-21 train', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
for f in ('RVOL15', 'RVT', 'RVC', 'RRT', 'ATRP15', 'DATRP'):
    a, b = tr[f].quantile([1 / 3, 2 / 3]); C[f + '_T'] = np.select([C[f] <= a, C[f] >= b, C[f].notna()], ['low', 'high', 'mid'], 'na')
def hl(X, f):
    xy = X.entry.dt.year
    return ' / '.join(f"{en} {X[(X[f + '_T'] == 'high') & xy.between(a, b)].ret.mean() - X[(X[f + '_T'] == 'low') & xy.between(a, b)].ret.mean():+.2%}" for en, a, b in ERAS)
def terc(X, f): return ' | '.join(f"{t} {X[X[f + '_T'] == t].ret.mean():+.2%} w{(X[X[f + '_T'] == t].ret > 0).mean():.0%}" for t in ('low', 'mid', 'high'))
print('\n(1) VOLUME READS: tercile means (all years) and high-minus-low by era  [cuts frozen on 2019-21]')
for f in ('RVOL15', 'RVT', 'RVC'):
    a, b = tr[f].quantile([1 / 3, 2 / 3])
    print(f"  {f:6s} cuts {a:.2f}x / {b:.2f}x")
    for nm, X in (('candidates', C), ('taken', C[C.TOOK])): print(f"     {nm:10s} {terc(X, f)} || high-low {hl(X, f)}")
    for v in ('low', 'mid', 'high'):
        for nm, X in (('cand', C[C.ATRP15_T == v]), ('taken', C[C.TOOK & (C.ATRP15_T == v)])): print(f"       ATRP15 {v:4s} {nm:5s} high-low {hl(X, f)}")
print('\n  volatility reads for reference:'); [print(f"  {f:6s} candidates {terc(C, f)} || high-low {hl(C, f)} | taken high-low {hl(C[C.TOOK], f)}") for f in ('ATRP15', 'DATRP', 'RRT')]
# ---- (2) grid
def grid(vol, volu, X=C, lab=''):
    xy = X.entry.dt.year; base = X[xy <= 2021].ret.mean(); fav = {}
    print(f"\n(2) GRID {vol} x {volu} {lab}: cell mean % (n) by era; * = favourable on 2019-21 (above the 2019-21 mean {base:+.2%})")
    for v in ('low', 'mid', 'high'):
        row = []
        for u in ('low', 'mid', 'high'):
            c = X[(X[vol + '_T'] == v) & (X[volu + '_T'] == u)]; cy = c.entry.dt.year; m0 = c[cy <= 2021].ret.mean(); fav[(v, u)] = m0 > base
            row.append(f"{volu} {u:4s}{'*' if fav[(v, u)] else ' '} " + '/'.join(f"{c[cy.between(a, b)].ret.mean() * 100:+.2f}({int(cy.between(a, b).sum())})" for _, a, b in ERAS))
        print(f"   {vol} {v:4s} | " + ' | '.join(row))
    F = np.array([fav.get((v, u), False) for v, u in zip(X[vol + '_T'], X[volu + '_T'])])
    print('   favourable cells minus rest: ' + ' / '.join(f"{en} {X[F & xy.between(a, b)].ret.mean() - X[~F & xy.between(a, b)].ret.mean():+.2%} (n {int((F & xy.between(a, b)).sum())})" for en, a, b in ERAS))
    return fav
GR = {}
for vol, volu in (('ATRP15', 'RVT'), ('ATRP15', 'RVC'), ('ATRP15', 'RVOL15'), ('DATRP', 'RVT'), ('DATRP', 'RVC')): GR[(vol, volu)] = grid(vol, volu)
for vol, volu in (('ATRP15', 'RVT'), ('ATRP15', 'RVC')): grid(vol, volu, C[C.TOOK], '(taken trades; cells from taken 2019-21)')
# ---- (3) size gate on the book
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:30s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
def era_stats(r):
    out = []
    for e, (a, b) in E3:
        rr = r[(r.index.year >= a) & (r.index.year <= b)]; c = mstats(rr); out.append(f"{e} Sh {c[0]:.2f} DD {c[2]:.1%}")
    return ' | '.join(out)
base, nb = book(); print('\n(3) SIZE GATE (6 slots, ratio order; unfavourable-cell trades at 0.5x, rest of the slot in cash)'); print(fmt('LIVE', base, nb) + ' || ' + era_stats(base))
for (vol, volu), fav in GR.items():
    if vol != 'ATRP15' or volu == 'RVOL15': continue
    F = np.array([fav.get((v, u), True) for v, u in zip(C[vol + '_T'], C[volu + '_T'])])
    for nm, mask in (('15m track', ~C.h1.values), ('both tracks', np.ones(len(C), bool))):
        w = np.where(mask & ~F, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd)
        print(fmt(f'{volu} gate, {nm}', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'} || " + era_stats(r))
for f in ('RVT', 'RVC'):
    for nm, mask in (('15m track', ~C.h1.values), ('both tracks', np.ones(len(C), bool))):
        w = np.where(mask & (C[f + '_T'] == 'low').values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd)
        print(fmt(f'{f} low tercile 0.5x, {nm}', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'} || " + era_stats(r))
pd.to_pickle(C[['tk', 'h1', 'entry', 'exit', 'ret', 'TOOK', 'RVOL15', 'RVT', 'RVC', 'RRT', 'ATRP15', 'DATRP', 'RATIO']], '/home/claude/data833/r905.pkl'); print('saved r905.pkl')
