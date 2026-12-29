"""913 (declared in IDEOLOGY before results): published filters aimed at the system's biggest misses. Run from the repo root: python3 xs/report_913_filters.py"""
import sys, glob, math, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
def rth(b):
    b = b.copy(); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; return b[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close', 'volume']]
def ent(r, w=40, nb=10):
    out = np.full(len(r), np.nan)
    for i in range(w, len(r)):
        x = r[i - w + 1:i + 1]; lo, hi = x.min(), x.max()
        if hi <= lo: out[i] = 0.0; continue
        c = np.bincount(np.minimum(((x - lo) / (hi - lo) * nb).astype(int), nb - 1), minlength=nb) / w; c = c[c > 0]; out[i] = -(c * np.log(c)).sum() / np.log(nb)
    return out
Phi = np.vectorize(lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2))))
def asof(s, ts):
    i = s.index.searchsorted(ts.values, side='right') - 1; v = s.values[np.clip(i, 0, None)]; return np.where(i >= 0, v, np.nan)
BAR, DAY = {}, {}
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk == 'SPY': continue
    b = rth(pd.read_parquet(f))
    if len(b) < 500: continue
    dp = b.close.diff(); sd = dp.rolling(96).std().shift(1); buy = pd.Series(Phi((dp / sd).fillna(0).values), index=b.index)
    oiv = (2 * buy - 1) * b.volume; b['OI4'] = oiv.rolling(4).sum() / b.volume.rolling(4).sum(); b.loc[sd.isna(), 'OI4'] = np.nan
    b['H'] = ent(np.log(b.close).diff().values); BAR[tk] = b[['OI4', 'H']]
    d = b.groupby(b.index.normalize()).agg(high=('high', 'max'), close=('close', 'last')); r = d.close.pct_change()
    up = (r > 0).astype(float).rolling(60).mean(); dn = (r < 0).astype(float).rolling(60).mean()
    # known before the session: everything through the PRIOR close
    DAY[tk] = pd.DataFrame({'FIP': (up - dn).shift(1), 'PRET60': (d.close / d.close.shift(60) - 1).shift(1), 'NEAR': (d.close / d.high.rolling(252).max()).shift(1)})
print('names', len(BAR), flush=True)
S = rth(pd.read_parquet(glob.glob(LSE + 'SPY_15m_*.parquet')[0])); dc = S.close.groupby(S.index.normalize()).last()
c945 = S[(S.index.hour == 9) & (S.index.minute == 45)].close; c945.index = c945.index.normalize(); FH = (c945 / dc.shift(1).reindex(c945.index) - 1)

T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
F = pd.read_pickle('/home/claude/data907/out/flips907.pkl')['F1'][['tk', 'entry', 'h1', 'mfe_atr']].drop_duplicates(['tk', 'entry', 'h1']); C = C.merge(F, on=['tk', 'entry', 'h1'], how='left')
C['NEVER'] = np.where(C.mfe_atr.isna(), np.nan, ((C.mfe_atr < .5) & (C.ret <= 0)).astype(float))
tb = C.entry - pd.Timedelta('15min'); day = C.entry.dt.normalize()
for col in ('FIP', 'PRET60', 'NEAR', 'OI4', 'H'): C[col] = np.nan
for tk, g in C.groupby('tk'):
    if tk not in BAR: continue
    for col in ('OI4', 'H'): C.loc[g.index, col] = asof(BAR[tk][col], tb[g.index])
    for col in ('FIP', 'PRET60', 'NEAR'): C.loc[g.index, col] = DAY[tk][col].reindex(day[g.index]).values
C['FH'] = np.where(C.entry.dt.hour * 60 + C.entry.dt.minute >= 600, FH.reindex(day).values, np.nan)
C['LOWs'] = np.where(C.H.isna(), np.nan, (C.H < .8).astype(float))
y = C.entry.dt.year; C['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); C['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4]); C['mon'] = C.entry.dt.strftime('%Y-%m')
def terc(col):
    m = C.entry.dt.to_period('M'); lo, hi = {}, {}
    for mm in sorted(m.unique()):
        w = C[(m < mm) & (m >= mm - 12)][col].dropna()
        if len(w) >= 100: lo[mm], hi[mm] = w.quantile(1 / 3), w.quantile(2 / 3)
    l, h = m.map(lo).astype(float), m.map(hi).astype(float); v = C[col]
    C[col + '_t'] = np.where(l.isna() | v.isna(), np.nan, np.where(v <= l, 0, np.where(v >= h, 2, 1)))
for col in ('FIP', 'NEAR', 'FH', 'OI4'): terc(col)
print('coverage: ' + ' '.join(f"{c} {C[c + '_t'].notna().mean():.0%}" for c in ('FIP', 'NEAR', 'FH', 'OI4')) + f" | stock H {C.H.notna().mean():.0%}")

# ---- miss breakdown on taken trades (reprint)
order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(C), bool)
for j in order:
    e = C.entry.values[j]; op = [o for o in op if o > e]
    if len(op) >= N: continue
    op.append(C.exit.values[j]); took[j] = True
C['TOOK'] = took; K = C[took]; L = K[K.ret <= 0]
print(f"MISS: taken {len(K)}, win {(K.ret > 0).mean():.1%}, NEVER-WORKED {L.NEVER.mean():.0%} of losers, {L[L.NEVER == 1].ret.sum() / L.ret.sum():.0%} of loss $")
tod = C.entry.dt.hour * 60 + C.entry.dt.minute
for a, b_, nm in ((570, 571, '9:30'), (585, 631, '9:45-10:30'), (631, 690, '10:45-11:15'), (690, 840, '11:30-13:45')):
    g = K[(tod[took] >= a) & (tod[took] < b_)]; print(f"  taken entries {nm:12s} n {len(g):4d} win {(g.ret > 0).mean():.0%} avg {g.ret.mean():+.2%} NEVER {g.NEVER.mean():.0%}")

CTRL = {'FIP': ['PRET60'], 'NEAR': [], 'FH': [], 'OI4': ['RVOL15', 'STR15']}; PASS = {}
def test(col, G, lab):
    Z = G[G[col + '_t'].isin([0, 2])].copy(); Z['TOP'] = (Z[col + '_t'] == 2).astype(float); res = []
    for yv, f, sgn in (('ret', lambda v: f'{v:+.2%}', 1), ('mfe_atr', lambda v: f'{v:+.2f}', 1), ('NEVER', lambda v: f'{v:+.1%}', -1)):
        Z2 = Z.dropna(subset=[yv, 'TOP'] + CTRL[col]); X = sm.add_constant(Z2[['TOP'] + CTRL[col]])
        r = sm.OLS(Z2[yv], X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z2.mon)[0]})
        d = lambda q: q[q.TOP == 1][yv].mean() - q[q.TOP == 0][yv].mean(); tr, te = d(Z2[Z2.half == 'train']), d(Z2[Z2.half == 'test'])
        ok = sgn * r.tvalues['TOP'] >= 2 and sgn * tr > 0 and sgn * te > 0
        if yv in ('ret', 'NEVER'): res.append(ok)
        print(f"    {lab:5s} {yv:7s} top {f(Z2[Z2.TOP == 1][yv].mean())} vs bottom {f(Z2[Z2.TOP == 0][yv].mean())} (n {int(Z2.TOP.sum())}/{int((1 - Z2.TOP).sum())}) | coef {f(r.params['TOP'])} t {r.tvalues['TOP']:5.2f} | train {f(tr)} test {f(te)} {'PASS' if ok else 'fail'} | eras " + ' '.join(f"{e} {f(d(Z2[Z2.era == e]))}" for e in ERAS))
    return any(res)
NAMES = {'FIP': 'C1 frog-in-the-pan (smooth 60d climb)', 'NEAR': 'C2 52-week-high nearness', 'FH': 'C3 SPY first half-hour (entries >= 10:00)', 'OI4': 'C4 bulk-volume order imbalance'}
for col, nm in NAMES.items():
    print(f"\n{nm}"); p = test(col, C, 'all'); test(col, C[~C.h1], '15m'); test(col, C[C.h1], '1h'); PASS[col] = p
    if col == 'FH': print('    sign split: ' + ' | '.join(f"FH {'>0' if s else '<=0'}: ret {g.ret.mean():+.2%} NEVER {g.NEVER.mean():.0%} n {len(g)}" for s, g in C[C.FH.notna()].groupby(C.FH > 0)))

bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:44s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
def gate(nm, w):
    r, n = book(np.asarray(w, float)); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True); return r
base, nb = book(); print('\nSIZE GATES'); print(fmt('LIVE', base, nb))
for col, nm in NAMES.items(): gate(nm.split(' (')[0] + ': bottom tercile 0.5x', np.where(C[col + '_t'] == 0, .5, 1.0))
sd21 = base.rolling(21).std().shift(1); tgt = sd21.rolling(252, min_periods=60).median(); wd = (tgt / sd21).clip(.5, 1.5).fillna(1.0)
gate('C5 volatility-managed book', wd.reindex(C.entry.dt.normalize()).fillna(1.0).values)
gate('C6 midday entries (11:30-13:45) 0.5x', np.where((tod >= 690) & (tod < 840), .5, 1.0))
cond = ['LOWs'] + [c for c in NAMES if PASS[c]]; print(f"\nCOMBO conditions: {cond} (a C-condition is met in its top tercile)")
met = pd.concat([C.LOWs == 1] + [C[c + '_t'] == 2 for c in cond[1:]], axis=1).sum(axis=1); known = pd.concat([C.LOWs.notna()] + [C[c + '_t'].notna() for c in cond[1:]], axis=1).all(axis=1)
w = np.where(known & (met == 0), .5, np.where(known & (met == len(cond)), 1.25, 1.0)); gate(f"COMBO none 0.5x / all {len(cond)} 1.25x", w)
print('  by conditions met: ' + ' | '.join(f"{k}: n {len(g)} ret {g.ret.mean():+.2%} win {(g.ret > 0).mean():.0%} NEVER {g.NEVER.mean():.0%}" for k, g in C[known].groupby(met[known])))
C.to_pickle('/home/claude/data912/out/cand913.pkl')
