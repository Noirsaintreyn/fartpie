"""910b (declared in IDEOLOGY before results): Shannon entropy (10 bins, 40 bars) at the flip. Built from 909f (declared in IDEOLOGY before results): permutation entropy at the flip as a chop / trend read for options and the book. Run from the repo root: python3 xs/report_909f_entropy.py"""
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
    r = np.log(b.close).diff().values; hs = np.full(len(r), np.nan)
    for i in range(40, len(r)):
        x = r[i - 39:i + 1]; lo, hi = x.min(), x.max()
        if hi <= lo: hs[i] = 0.0; continue
        c = np.bincount(np.minimum(((x - lo) / (hi - lo) * 10).astype(int), 9), minlength=10) / 40.; c = c[c > 0]; hs[i] = -(c * np.log(c)).sum() / np.log(10)
    pe15 = pd.Series(hs, index=b.index)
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

# B1 book candidates
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True); C['te'] = C.entry
C = attach(C, 'entry', pd.Timedelta('15min')); C['LOW'] = np.where(C.PE15.isna(), np.nan, (C.PE15 < .8).astype(float))
F = pd.read_pickle('/home/claude/data907/out/flips907.pkl')['F1'][['tk', 'entry', 'h1', 'mfe_atr']].drop_duplicates(['tk', 'entry', 'h1'])
C = C.merge(F, on=['tk', 'entry', 'h1'], how='left'); y = C.entry.dt.year; C['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); C['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4]); C['mon'] = C.entry.dt.strftime('%Y-%m')
print(f"book candidates {len(C)}, with entropy {C.LOW.notna().mean():.0%}, LOW share {C.LOW.mean():.0%}")
for tr_, nm in ((False, '15m'), (True, '1h'), (None, 'taken trades (TOOK)')):
    G = C[C.LOW.notna()] if tr_ is None else C[C.LOW.notna() & (C.h1 == tr_)]
    if tr_ is None:
        order = C.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable').index; op = []; took = np.zeros(len(C), bool)
        for j in order:
            e = C.entry.values[j]; op = [o for o in op if o > e]
            if len(op) >= N: continue
            op.append(C.exit.values[j]); took[j] = True
        G = C[took & C.LOW.notna()]
    for col, f in (('ret', lambda v: f'{v:+.2%}'), ('mfe_atr', lambda v: f'{v:+.2f}')):
        Z = G.dropna(subset=[col]); r = sm.OLS(Z[col], sm.add_constant(Z.LOW)).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(Z.mon)[0]})
        d = lambda q: q[q.LOW == 1][col].mean() - q[q.LOW == 0][col].mean(); a, b = d(Z[Z.half == 'train']), d(Z[Z.half == 'test'])
        print(f"  B1 {nm:20s} {col:7s} LOW {f(Z[Z.LOW == 1][col].mean())} (win {(Z[Z.LOW == 1].ret > 0).mean():.0%}, n {int(Z.LOW.sum())}) vs HIGH {f(Z[Z.LOW == 0][col].mean())} (win {(Z[Z.LOW == 0].ret > 0).mean():.0%}) | diff t {r.tvalues['LOW']:.2f} train {f(a)} test {f(b)} {'PASS' if r.tvalues['LOW'] >= 2 and a > 0 and b > 0 else 'fail'} | eras " + ' '.join(f"{e} {f(d(Z[Z.era == e]))}" for e in ERAS))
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
base, nb = book(); print('B2 SIZE GATE'); print(fmt('LIVE', base, nb))
for nm, m in (('HIGH entropy 0.5x, 15m track', (C.LOW == 0) & ~C.h1), ('HIGH entropy 0.5x, both tracks', C.LOW == 0)):
    w = np.where(m.values, .5, 1.0); r, n = book(w); ok, ne, p = verdict(r, base, bd); print(fmt(nm, r, n) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
O = pd.read_pickle('/home/claude/data909/opt909e.pkl'); O = attach(O, 'te', pd.Timedelta('15min')); y = O.te.dt.year; O['half'] = np.where(y.isin([2019, 2020, 2021]), 'train', 'test'); O['era'] = np.select([y <= 2019, y <= 2021, y == 2022, y <= 2024], ERAS[:4], ERAS[4])
print('B3 options, TOP fifth flips (conservative / neutral / win / n | train / test | eras)')
for vn, xn in (('D-ATM', 'VT1.5'), ('D-ATM', 'VT1.0')):
    V = O[(O['var'] == vn) & (O.exit == xn) & O.PE15.notna()]
    for lab, g in (('all TOP', V), ('LOW entropy', V[V.PE15 < .8]), ('HIGH entropy', V[V.PE15 >= .8]), ('LOW + EM/IV', V[(V.PE15 < .8) & (V.S2_top == 1)])):
        tr, te = g[g.half == 'train'].ret_c.mean(), g[g.half == 'test'].ret_c.mean(); er = [g[g.era == e].ret_c.mean() for e in ERAS]
        ok = lab.startswith('LOW') and tr > 0 and te > 0 and sum(v > 0 for v in er if v == v) >= 4 and g.ret_c.mean() > V.ret_c.mean()
        print(f"  {vn} {xn} {lab:13s} {g.ret_c.mean():+6.1%} / {g.ret_n.mean():+6.1%} / {(g.ret_c > 0).mean():.0%} / {len(g):4d} | {tr:+6.1%} / {te:+6.1%} | " + ' '.join(f"{v:+.0%}" for v in er) + (f"  {'PASS' if ok else 'fail'}" if lab.startswith('LOW') else ''))
