"""912 (declared in IDEOLOGY before results): index entropy vs single-stock entropy. T2 book candidates, T3 stock 15m channel breaks. Run from the repo root: python3 xs/report_912_index_vs_stock_entropy.py"""
import sys, glob, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']; OUT = '/home/claude/data912/out/'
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
def low2(H):
    """own trailing-12-month bottom third (about 252 sessions x 26 bars), known before the bar"""
    q = H.rolling(6552, min_periods=2000).quantile(1 / 3).shift(1); return np.where(q.isna() | H.isna(), np.nan, (H <= q).astype(float))
q5 = rth(pd.read_parquet(glob.glob(LSE + 'QQQ_5m_*.parquet')[0]))
QQQ = q5.resample('15min', label='left', closed='left').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'}).dropna(subset=['close'])
SPY = rth(pd.read_parquet(glob.glob(LSE + 'SPY_15m_*.parquet')[0]))
IX = {}
for nm, b in (('QQQ', QQQ), ('SPY', SPY)):
    r = np.log(b.close).diff().values; H = pd.Series(ent(r), index=b.index); IX[nm] = pd.DataFrame({'H': H, 'L2': low2(H)})
    # what the measure reads: entropy vs how much one bar dominates the window (max |r| / mean |r|)
    a = pd.Series(np.abs(r), index=b.index); dom = a.rolling(40).max() / a.rolling(40).mean()
    print(f"{nm} 15m: {len(b)} bars, LOW share {(H < .8).mean():.0%}, corr(H, max|r| / mean|r| in the window) {H.corr(dom):+.2f}", flush=True)
ST = {}
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk == 'SPY': continue
    b = rth(pd.read_parquet(f))
    if len(b) < 500: continue
    r = np.log(b.close).diff().values; b['H'] = ent(r); b['L2'] = low2(b.H)
    pc = b.close.shift(1); tr = pd.concat([b.high - b.low, (b.high - pc).abs(), (b.low - pc).abs()], axis=1).max(axis=1); b['atr'] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    ST[tk] = b
print('stocks', len(ST), flush=True)
def era(y): return np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4])
def half(y): return np.where(y.isin([2019, 2020, 2021]), 'train', 'test')
def two(Z, col, f, grp, cuts=(('LOWi', 'LOWs'),)):
    for a_, b_ in cuts:
        Z2 = Z.dropna(subset=[col, a_, b_]); r = sm.OLS(Z2[col], sm.add_constant(Z2[[a_, b_]])).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z2[grp])[0]})
        out = []
        for v in (a_, b_):
            d = lambda q: q[q[v] == 1][col].mean() - q[q[v] == 0][col].mean(); tr, te = d(Z2[Z2.half == 'train']), d(Z2[Z2.half == 'test'])
            ok = r.tvalues[v] >= 2 and tr > 0 and te > 0
            out.append(f"{v} coef {f(r.params[v])} t {r.tvalues[v]:5.2f} (raw diff train {f(tr)} test {f(te)}) {'PASS' if ok else 'fail'} | eras " + ' '.join(f"{e} {f(d(Z2[Z2.era == e]))}" for e in ERAS))
        tab = Z2.groupby([a_, b_])[col].agg(['mean', 'count'])
        print(f"    {col}: " + ' || '.join(out)); print('      2x2 (index, stock) -> ' + ' | '.join(f"idx {'LOW' if i else 'HIGH'} stk {'LOW' if s else 'HIGH'} {f(m)} n {int(n)}" for (i, s), (m, n) in tab.iterrows()))

# ---------------- T2 book candidates (910b set)
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True)
F = pd.read_pickle('/home/claude/data907/out/flips907.pkl')['F1'][['tk', 'entry', 'h1', 'mfe_atr']].drop_duplicates(['tk', 'entry', 'h1']); C = C.merge(F, on=['tk', 'entry', 'h1'], how='left')
tb = C.entry - pd.Timedelta('15min')
for nm in ('QQQ', 'SPY'):
    C['H_' + nm] = IX[nm].H.reindex(tb).values; C['L2_' + nm] = IX[nm].L2.reindex(tb).values
C['Hs'] = [ST[k].H.get(t, np.nan) if k in ST else np.nan for k, t in zip(C.tk, tb)]; C['L2s'] = [ST[k].L2.get(t, np.nan) if k in ST else np.nan for k, t in zip(C.tk, tb)]
for nm in ('QQQ', 'SPY'): C['LOWi_' + nm] = np.where(C['H_' + nm].isna(), np.nan, (C['H_' + nm] < .8).astype(float))
C['LOWs'] = np.where(C.Hs.isna(), np.nan, (C.Hs < .8).astype(float)); C['win'] = (C.ret > 0).astype(float)
y = C.entry.dt.year; C['half'] = half(y); C['era'] = era(y); C['mon'] = C.entry.dt.strftime('%Y-%m')
print(f"\nT2 book candidates {len(C)}: with QQQ H {C.H_QQQ.notna().mean():.0%}, stock H {C.Hs.notna().mean():.0%}; QQQ LOW share {C.LOWi_QQQ.mean():.0%}, stock LOW share {C.LOWs.mean():.0%}, corr(H_QQQ, H_stock) {C.H_QQQ.corr(C.Hs):+.2f}")
pct = lambda v: f'{v:+.2%}'; atr_ = lambda v: f'{v:+.2f}'; wr = lambda v: f'{v:+.1%}'
for trk, nm in ((False, '15m'), (True, '1h')):
    G = C[C.h1 == trk].copy()
    for ix in ('QQQ', 'SPY'):
        G['LOWi'] = G['LOWi_' + ix]; G['L2i'] = G['L2_' + ix]
        print(f"  T2 {nm} track, index {ix} (fixed 0.8 cut)")
        for col, f in (('ret', pct), ('mfe_atr', atr_), ('win', wr)): two(G, col, f, 'mon')
        if ix == 'QQQ':
            print(f"  T2 {nm} track, index QQQ, secondary cut (own trailing-12m bottom third)")
            for col, f in (('ret', pct), ('mfe_atr', atr_)): two(G.rename(columns={'L2i': 'L2_idx', 'L2s': 'L2_stk'}), col, f, 'mon', cuts=(('L2_idx', 'L2_stk'),))
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:40s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print('T2 SIZE GATE'); print(fmt('LIVE', base, nb))
for nm, m in (('QQQ HIGH entropy 0.5x, 15m track', (C.LOWi_QQQ == 0) & ~C.h1), ('QQQ HIGH and stock HIGH 0.5x, 15m track', (C.LOWi_QQQ == 0) & (C.LOWs == 0) & ~C.h1)):
    w = np.where(m.values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}", flush=True)

# ---------------- T3 stock channel breaks on 15m
rows = []
for tk, b in ST.items():
    c, h, l, a = b.close.values, b.high.values, b.low.values, b.atr.values
    chH = b.high.shift(1).rolling(40).max().values; chL = b.low.shift(1).rolling(40).min().values
    side = np.where(c > chH, 1, np.where(c < chL, -1, 0)); prev = np.r_[0, side[:-1]]; idx = np.where((side != 0) & (side != prev))[0]
    Hi = IX['QQQ'].H.reindex(b.index).values; L2i = IX['QQQ'].L2.reindex(b.index).values; Hs = b.H.values; L2s = b.L2.values; n = len(c)
    for i in idx:
        if not np.isfinite(a[i]) or not np.isfinite(Hs[i]): continue
        s = side[i]; ep = c[i]; res = np.nan
        for k in range(i + 1, min(i + 41, n)):
            fav = (h[k] - ep) if s == 1 else (ep - l[k]); adv = (ep - l[k]) if s == 1 else (h[k] - ep)
            if adv >= a[i]: res = 0.0; break
            if fav >= a[i]: res = 1.0; break
        rows.append((tk, b.index[i], s, res, Hs[i], Hi[i], L2s[i], L2i[i]))
R = pd.DataFrame(rows, columns=['tk', 't', 'side', 'held', 'Hs', 'Hi', 'L2_stk', 'L2_idx']); R.to_pickle(OUT + 'breaks912.pkl')
print(f"\nT3 stock 15m channel breaks: {len(R)} fresh breaks, {R.held.notna().mean():.0%} resolved within 40 bars, held {R.held.mean():.1%}", flush=True)
R = R.dropna(subset=['held', 'Hi']); y = R.t.dt.year; R['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); R['era'] = era(y); R['day'] = R.t.dt.normalize()
R['LOWs'] = (R.Hs < .8).astype(float); R['LOWi'] = (R.Hi < .8).astype(float)
for sd, nm in ((1, 'LONG breaks (up)'), (-1, 'SHORT breaks (down)')):
    G = R[R.side == sd]; print(f"  T3 {nm}: n {len(G)}, held {G.held.mean():.1%}")
    two(G, 'held', wr, 'day'); print('   secondary cut (own trailing-12m bottom third)'); two(G, 'held', wr, 'day', cuts=(('L2_idx', 'L2_stk'),))
