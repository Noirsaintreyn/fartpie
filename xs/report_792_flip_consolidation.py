"""792: vector flips after a consolidation inside the noise band (COILED / CONSOL-IN / BREAK-ONLY / NEITHER). Declared in IDEOLOGY.md before results."""
import sys, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_707_learner_largecap import N, UP, bars15
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
C = pd.read_pickle('/home/claude/data772/c788.pkl')[['tk', 'entry', 'exit', 'ret', 'RATIO', 'h1', 'TOOK']].sort_values('entry').reset_index(drop=True)
def bands(H):
    """per 15m RTH bar: inside its day's noise band at its slot? and above the upper band? (paper definition, 14 prior sessions)"""
    d = H.reset_index().rename(columns={'index': 'dt'}) if 'dt' not in H.columns else H.reset_index(drop=True)
    d['day'] = d.dt.dt.normalize(); d['slot'] = d.dt.dt.hour * 60 + d.dt.dt.minute + 15
    o = d.groupby('day').open.transform('first'); pc = d.groupby('day').close.last().shift(1); d['pc'] = d.day.map(pc)
    d['mv'] = (d.close / o - 1).abs()
    P = d.pivot_table(index='day', columns='slot', values='mv'); S = P.rolling(14, min_periods=14).mean().shift(1)
    sig = S.stack().rename('sig'); d = d.join(sig, on=['day', 'slot'])
    ub = np.maximum(o, d.pc) * (1 + d.sig); lb = np.minimum(o, d.pc) * (1 - d.sig)
    d['inside'] = ((d.close <= ub) & (d.close >= lb)).astype(float).where(d.sig.notna() & d.pc.notna()); d['above'] = (d.close > ub).astype(float).where(d.sig.notna() & d.pc.notna())
    return d.set_index('dt')
C['CONSOL'] = np.nan; C['BREAK'] = np.nan
for f in sorted(glob.glob(f'{UP}lse_ohlcv_cache/*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]; g = C[C.tk == tk]
    if not len(g): continue
    H = bars15(f); H.index.name = 'dt'; B = bands(H.reset_index()); ins = B.inside.values; ab = B.above.values; idx = B.index
    ks = idx.searchsorted(g.entry.values) - 1
    C.loc[g.index, 'CONSOL'] = [float(np.nansum(ins[k - 8:k]) >= 6) if k >= 8 and np.isfinite(ins[k - 8:k]).sum() == 8 else np.nan for k in ks]
    C.loc[g.index, 'BREAK'] = [ab[k] if k >= 0 else np.nan for k in ks]
C['GRP'] = np.select([(C.CONSOL == 1) & (C.BREAK == 1), (C.CONSOL == 1) & (C.BREAK == 0), (C.CONSOL == 0) & (C.BREAK == 1), (C.CONSOL == 0) & (C.BREAK == 0)], ['COILED', 'CONSOL-IN', 'BREAK-ONLY', 'NEITHER'], 'na')
yr = C.entry.dt.year; ERAS = (('2019-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))
print(f"792: {len(C)} candidates; groups: " + ', '.join(f"{g} {(C.GRP == g).mean():.0%}" for g in ('COILED', 'CONSOL-IN', 'BREAK-ONLY', 'NEITHER', 'na')))
def st(x): return f"{x.ret.mean()*100:+.2f}% w{(x.ret > 0).mean():.0%} n{len(x)}" if len(x) else 'n0'
for lab, X in (('cand', C), ('taken', C[C.TOOK])):
    xy = X.entry.dt.year; print(f"\n  {lab}")
    for gname in ('COILED', 'CONSOL-IN', 'BREAK-ONLY', 'NEITHER'):
        print(f"   {gname:10s} " + ' | '.join(f"{en} {st(X[(X.GRP == gname) & xy.between(a, b)])}" for en, a, b in ERAS))
    print(f"   consolidation (any) minus not: " + ' | '.join(f"{en} {(X[(X.CONSOL == 1) & xy.between(a, b)].ret.mean() - X[(X.CONSOL == 0) & xy.between(a, b)].ret.mean())*100:+.2f}pp" for en, a, b in ERAS))
    print(f"   flip above the band minus inside: " + ' | '.join(f"{en} {(X[(X.BREAK == 1) & xy.between(a, b)].ret.mean() - X[(X.BREAK == 0) & xy.between(a, b)].ret.mean())*100:+.2f}pp" for en, a, b in ERAS))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(keys, asc, skip=None):
    Y = C if skip is None else C[~skip]
    Y = Y.sort_values(['entry'] + keys, ascending=[True] + asc, kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r_ in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r_ / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r_, n):
    c = mstats(r_); return f"  {nm:26s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r_, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(['RATIO', 'h1', 'tk'], [False, True, True]); print('\n  BOOKS (6 slots)'); print(fmt('LIVE (ratio order)', base, nb))
C['_c'] = (C.GRP == 'COILED').astype(int)
for nm, keys, asc, sk in (('COILED first', ['_c', 'RATIO', 'h1', 'tk'], [False, False, True, True], None), ('skip NEITHER', ['RATIO', 'h1', 'tk'], [False, True, True], (C.GRP == 'NEITHER').values),
                          ('(info) skip CONSOL-IN', ['RATIO', 'h1', 'tk'], [False, True, True], (C.GRP == 'CONSOL-IN').values)):
    r_, n = book(keys, asc, sk); ok, ne, p = verdict(r_, base, bd); print(fmt(nm, r_, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
