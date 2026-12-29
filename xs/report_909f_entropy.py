"""909f (declared in IDEOLOGY before results): permutation entropy at the flip as a chop / trend read for options and the book. Run from the repo root: python3 xs/report_909f_entropy.py"""
import sys, glob, numpy as np, pandas as pd, warnings, statsmodels.api as sm
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
LSE = '/mnt/user-data/uploads/fartpie/lse_ohlcv_cache/'; ERAS = ['18-19', '20-21', '22', '23-24', '25-26']
def perm_entropy(c, w):
    """normalised order-3 permutation entropy of the last w closes at each index (NaN before w)."""
    a, b, d = c[:-2], c[1:-1], c[2:]
    pat = np.select([(a < b) & (b < d), (a < d) & (d <= b), (d <= a) & (a < b), (b <= a) & (a < d), (b < d) & (d <= a)], [0, 1, 2, 3, 4], 5)
    out = np.full(len(c), np.nan); n = w - 2
    if len(pat) < n: return out
    oh = np.zeros((len(pat), 6)); oh[np.arange(len(pat)), pat] = 1; cs = np.vstack([np.zeros(6), np.cumsum(oh, axis=0)])
    cnt = cs[n:] - cs[:-n]; p = cnt / n; ent = -np.nansum(np.where(p > 0, p * np.log(p), 0), axis=1) / np.log(6)
    out[w - 1:] = ent; return out
PE = {}
for f in sorted(glob.glob(LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None); b = b.drop_duplicates('t').set_index('t').sort_index()
    m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]
    if len(b) < 500: continue
    pe15 = pd.Series(perm_entropy(b.close.values, 64), index=b.index)
    dc = b.close.groupby(b.index.normalize()).last(); ped = pd.Series(perm_entropy(dc.values, 40), index=dc.index).shift(1)
    PE[tk] = (pe15, ped)
print('names with entropy', len(PE), flush=True)
def attach(D, tcol, start_offset):
    p15, pd_ = [], []
    for tk, t in zip(D.tk, D[tcol]):
        if tk not in PE: p15.append(np.nan); pd_.append(np.nan); continue
        s15, sd = PE[tk]; tb = t - start_offset
        p15.append(s15.get(tb, np.nan)); pd_.append(sd.get(t.normalize(), np.nan))
    D['PE15'] = p15; D['PED'] = pd_; return D
def terc(D, col):
    D = D.sort_values('te'); m = D.te.dt.to_period('M'); lo, hi = {}, {}
    for mm in sorted(m.unique()):
        w = D[(m < mm) & (m >= mm - 12)][col].dropna()
        if len(w) >= 100: lo[mm], hi[mm] = w.quantile(1 / 3), w.quantile(2 / 3)
    l, h = m.map(lo).astype(float), m.map(hi).astype(float)
    D[col + '_b'] = np.where(l.isna() | D[col].isna(), None, np.where(D[col] <= l, 'LOW', np.where(D[col] >= h, 'HIGH', 'MID'))); return D
O = pd.read_pickle('/home/claude/data909/opt909e.pkl')
O = attach(O, 'te', pd.Timedelta('15min')); O = terc(O, 'PE15'); O = terc(O, 'PED')
y = O.te.dt.year; O['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); O['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4]); O['mon'] = O.te.dt.strftime('%Y-%m')
print(f"PE15 median {O.PE15.median():.3f} (IQR {O.PE15.quantile(.25):.3f}-{O.PE15.quantile(.75):.3f}), PED median {O.PED.median():.3f}; corr(PE15, PED) {O[['PE15', 'PED']].corr().iloc[0, 1]:+.2f}")
S = O[(O['var'] == 'W-ATM') & (O.exit == 'VT1.5')].copy(); S['hit'] = (S.stock_ret > 0).astype(float)
print('\nT1 stock side, TOP 15m flips, +1.5 ATR target vs -0.5 ATR stop (break-even hit rate 25%):')
for col in ('PE15', 'PED'):
    G = S[S[col + '_b'].isin(['LOW', 'HIGH'])].copy(); G['low'] = (G[col + '_b'] == 'LOW').astype(float)
    r = sm.OLS(G.stock_ret, sm.add_constant(G.low)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(G.mon)[0]})
    cells = ' | '.join(f"{b}: hit {S[S[col + '_b'] == b].hit.mean():.0%} ret {S[S[col + '_b'] == b].stock_ret.mean():+.2%} n {(S[col + '_b'] == b).sum()}" for b in ('LOW', 'MID', 'HIGH'))
    tr = G[G.half == 'train']; te = G[G.half == 'test']
    d = lambda x: x[x.low == 1].stock_ret.mean() - x[x.low == 0].stock_ret.mean()
    print(f"  {col}: {cells} | LOW-HIGH ret {d(G):+.2%} t {r.tvalues['low']:.2f} train {d(tr):+.2%} test {d(te):+.2%} | eras " + ' '.join(f"{e} {d(G[G.era == e]):+.2%}" for e in ERAS))
print('\nT2 options (conservative mean / neutral mean / win / n | train / test | eras):')
for vn, xn in (('D-ATM', 'VT1.5'), ('D-ATM', 'VT1.0'), ('W-ATM', 'VT1.5')):
    V = O[(O['var'] == vn) & (O.exit == xn) & O.PE15_b.notna()]; allm = V.ret_c.mean()
    for lab, g in (('all TOP', V), ('LOW PE15', V[V.PE15_b == 'LOW']), ('HIGH PE15', V[V.PE15_b == 'HIGH']), ('LOW PED', V[V.PED_b == 'LOW']), ('HIGH PED', V[V.PED_b == 'HIGH']),
                   ('LOW PE15 + EM/IV', V[(V.PE15_b == 'LOW') & (V.S2_top == 1)]), ('LOW PED + EM/IV', V[(V.PED_b == 'LOW') & (V.S2_top == 1)])):
        if len(g) < 30: print(f"  {vn} {xn} {lab:18s} n {len(g)} (too few)"); continue
        tr, te = g[g.half == 'train'].ret_c.mean(), g[g.half == 'test'].ret_c.mean(); er = [g[g.era == e].ret_c.mean() for e in ERAS]
        ok = lab.startswith('LOW') and tr > 0 and te > 0 and sum(v > 0 for v in er if v == v) >= 4 and g.ret_c.mean() > allm
        print(f"  {vn} {xn} {lab:18s} {g.ret_c.mean():+6.1%} / {g.ret_n.mean():+6.1%} / win {(g.ret_c > 0).mean():.0%} / n {len(g):4d} | {tr:+6.1%} / {te:+6.1%} | " + ' '.join(f"{v:+.0%}" for v in er) + (f"  {'PASS' if ok else 'fail'}" if lab.startswith('LOW') else ''))
    print()
# T3 size gate on the live book
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True); C['te'] = C.entry
C = attach(C, 'entry', pd.Timedelta('15min')); C = terc(C, 'PE15').sort_index()
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(w=None):
    Y = C.assign(W=1.0 if w is None else w).sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0
    for e, x, r, ww in zip(Y.entry.values, Y.exit.values, Y.ret.values, Y.W.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; dd = pd.Timestamp(x).normalize(); pnl[dd] = pnl.get(dd, 0.0) + ww * r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n
def fmt(nm, r, n):
    c = mstats(r); return f"  {nm:34s} trades {n:4d} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb = book(); print(f'T3 SIZE GATE (book candidates with PE15 {C.PE15.notna().mean():.0%})'); print(fmt('LIVE', base, nb))
w = np.where(((C.PE15_b == 'HIGH') & ~C.h1).values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd); print(fmt('HIGH PE15 0.5x, 15m track', r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
