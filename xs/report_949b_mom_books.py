"""949b (declared in IDEOLOGY before results): 12-1 momentum and breadth in the books and in the XR model. Run from the repo root."""
import sys, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from sklearn.ensemble import HistGradientBoostingRegressor as HGBR
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
from report_697_highprob_book import book as hp_book, metrics
import report_949_names as NM
P = NM.daily_lse(); P.pop('SPY') if 'SPY' in P else None; mom = (np.log(P.ffill()).shift(21) - np.log(P.ffill()).shift(252))
def prior(df, tk, d):
    if tk not in df: return np.nan
    k = df.index.searchsorted(pd.Timestamp(d).normalize()) - 1; return df[tk].iat[k] if k >= 0 else np.nan
print('949b MOMENTUM AND BREADTH IN THE BOOKS AND THE XR MODEL\n(1) LIVE large-cap book')
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True); C['MOM'] = [prior(mom, tk, d) for tk, d in zip(C.tk, C.entry)]
bd = pd.bdate_range(C.entry.min().normalize(), C.exit.max().normalize())
def book(D):
    Y = D.sort_values(['entry', 'RATIO', 'h1', 'tk'], ascending=[True, False, True, True], kind='stable'); op = []; pnl = {}; n = 0; w = 0
    for e, x, r in zip(Y.entry.values, Y.exit.values, Y.ret.values):
        op = [o for o in op if o > e]
        if len(op) >= N: continue
        op.append(x); n += 1; w += r > 0; d = pd.Timestamp(x).normalize(); pnl[d] = pnl.get(d, 0.0) + r / N
    return pd.Series(pnl).reindex(bd).fillna(0.0), n, w / max(n, 1)
def fmt(nm, r, n, w):
    c = mstats(r); return f"  {nm:30s} trades {n:5d} win {w:5.1%} | CAGR {c[1]:+.1%} Sharpe {c[0]:.2f} maxDD {c[2]:.1%} | " + ' '.join(f"{e} {ec(r, a, b):+.1%}" for e, (a, b) in E3)
base, nb, wb = book(C); print(fmt('LIVE', base, nb, wb))
print('   candidates: MOM12 < 0 n {} win {:.1%} mean {:+.3%} | MOM12 >= 0 n {} win {:.1%} mean {:+.3%}'.format((C.MOM < 0).sum(), (C[C.MOM < 0].ret > 0).mean(), C[C.MOM < 0].ret.mean(), (C.MOM >= 0).sum(), (C[C.MOM >= 0].ret > 0).mean(), C[C.MOM >= 0].ret.mean()))
r, n, w = book(C[~(C.MOM < 0)]); ok, ne, p = verdict(r, base, bd); print(fmt('skip names with 12-1 return < 0', r, n, w) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
print('\n(2) DAILY high-prob book')
def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix
S = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); S['t'] = naive(S.t); S['exit'] = naive(S.exit)
tt = S.t.values; v = S.W_O300.values; cut = np.full(len(S), np.nan)
for d in np.unique(tt):
    a, b_ = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d)
    if b_ - a >= 100: cut[tt == d] = np.quantile(v[a:b_], .8)
S['top'] = (v >= cut) & ~np.isnan(cut); RAW = pd.read_pickle(SP + 'daily660.pkl')
rj = json.load(open('/home/claude/data924/raw/VIX_1d.json'))['chart']['result'][0]
vx = pd.Series(rj['indicators']['quote'][0]['close'], index=pd.to_datetime(rj['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna(); vx = vx[~vx.index.duplicated()]
C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk)) if t in RAW}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]
CA = pd.concat({t: RAW[t].close for t in sorted(set(S.tk)) if t in RAW}, axis=1); CA.index = naive(CA.index); CA = CA.ffill(); momD = np.log(CA).shift(21) - np.log(CA).shift(252)
S['MOM'] = [prior(momD, tk, d) for tk, d in zip(S.tk, S.t)]
idx = C_.index; st = S.t.min(); eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
def show(nm, D):
    eq, tk_, _ = hp_book(D.assign(score=D.W_O300), C_, 6, 'score'); f = metrics(eq, idx >= st); er = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}
    print(f"  {nm:30s} flips {len(D):5d} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v_:+.1%}" for k, v_ in er.items()))
    return f, er
SEL = S[S.top & S.GATE]; bf, ber = show('BASE: top + VIX relief', SEL)
f, er = show('skip 12-1 return < 0', SEL[~(SEL.MOM < 0)]); ne = sum(er[k] > ber[k] for k in er); print(f"      eras better {ne}/4 -> {'PASS' if f['Sharpe'] > bf['Sharpe'] and f['MDD'] >= bf['MDD'] and ne >= 3 else 'fail'}")
print('\n(3) XR MODEL: 943e features vs + HTF_DIR_ER + MOM12 + BEARSHARE (fit 2019-21). test-years top fifth: WIN / R / XR / peak (n) | eras R')
E = pd.read_pickle('/home/claude/data938/events949.pkl'); Pp = pd.read_pickle('/home/claude/data938/persist947.pkl')[['tk', 'tf', 't', 'side', 'HTF_DIR_ER']]
A = pd.read_pickle('/home/claude/data938/events948a.pkl')[['tk', 'tf', 't', 'side', 'BEARSHARE']]
E = E.merge(Pp, on=['tk', 'tf', 't', 'side'], how='left').merge(A, on=['tk', 'tf', 't', 'side'], how='left')
base_f = ['ENT40', 'HARR', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS', 'VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP', 'BRE', 'BRE_OPP', 'RVOL', 'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp', 'TODm']
add = ['HTF_DIR_ER', 'MOM12', 'BEARSHARE']; hp = dict(max_depth=3, learning_rate=.05, max_iter=300, l2_regularization=1.0, min_samples_leaf=80, random_state=0); wins = 0
for tf in ('15m', '1h', '4h', 'D'):
    G = E[E.tf == tf]; tr = G[G.half == 'train']; te = G[G.half == 'test']; res = {}
    for nm, fs in (('943e', base_f), ('+mom/breadth', base_f + add)):
        fs = [f for f in fs if not (tf == 'D' and f == 'TODm')]; m = HGBR(**hp).fit(tr[fs], tr.XR); c = np.quantile(m.predict(tr[fs]), .8); tp = te[m.predict(te[fs]) >= c]; res[nm] = tp
        print(f"   {tf:3s} {nm:13s} {tp.WIN.mean():.1%} / {tp.R.mean():+.2f} / {tp.XR.mean():+.2f} / {tp.mfe.median():.2f} (n {len(tp)}) | " + ' ; '.join(f"{e} {q.R.mean():+.2f}" for e, q in tp.groupby('era') if len(q) >= 15)
              + f" | long share {(tp.side == 1).mean():.0%}")
    wins += res['+mom/breadth'].R.mean() > res['943e'].R.mean() and res['+mom/breadth'].XR.mean() > res['943e'].XR.mean()
print(f"  PASS(3a) 54 names: better on {wins}/4 -> {'PASS' if wins >= 3 else 'FAIL'}")
O = pd.read_pickle('/home/claude/data938/oos949.pkl'); FS = ['ENT40', 'DIST', 'FLIPBAR', 'PUSH12', 'EXT_EMA20', 'RANGE_POS', 'VR4', 'AC1', 'PERM', 'JSHARE', 'SEMI', 'JZ', 'HAWK', 'CP10', 'DRIFT', 'FPP', 'RVOL', 'HTF_AGREE', 'MKT_AGREE', 'side', 'stop_atr', 'atrp', 'MOM12']
ok = []
for tf in ('1h', 'D'):
    fs = FS + (['TODm'] if tf == '1h' else []); tr = E[(E.tf == tf) & (E.half == 'train')]; m = HGBR(**hp).fit(tr[fs], tr.XR); c = np.quantile(m.predict(tr[fs]), .8)
    G = O[O.tf == tf].copy(); G['p'] = m.predict(G[fs]); tp = G[G.p >= c]; good = tp.R.mean() > G.R.mean() and tp.XR.mean() > G.XR.mean(); ok.append(good)
    print(f"   transfer {tf:2s}: top {len(tp)} win {tp.WIN.mean():.1%} R {tp.R.mean():+.2f} XR {tp.XR.mean():+.2f} vs all {G.WIN.mean():.1%} / {G.R.mean():+.2f} / {G.XR.mean():+.2f} | by year R: " +
          ' ; '.join(f"{y} {q[q.p >= c].R.mean():+.2f} vs {q.R.mean():+.2f}" for y, q in G.groupby('yr')) + f" -> {'ok' if good else 'no'}")
print(f"  PASS(3b) transfer: {sum(ok)}/2 -> {'PASS' if all(ok) else 'FAIL'}")
