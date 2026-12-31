"""945 (declared in IDEOLOGY before results): BEARSHARE (948a) inside the live large-cap book and the daily high-prob book. Run from the repo root."""
import sys, glob, json, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
import report_943_remodel as R9
from report_689_reversal_regime import SP
from report_707_learner_largecap import N
from report_740_afml_lc import verdict, ec, E3
from report_718_intraday_learner import mstats
from report_697_highprob_book import book as hp_book, metrics
regs = {}
for f in sorted(glob.glob(R9.LSE + '*_15m_*.parquet')):
    tk = f.split('/')[-1].split('_')[0]
    if tk == 'SPY': continue
    b = pd.read_parquet(f); b['t'] = pd.to_datetime(b.datetime, utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
    b = b.drop_duplicates('t').set_index('t').sort_index()[['open', 'high', 'low', 'close', 'volume']]; b['volume'] = b.volume.fillna(0); m = b.index.hour * 60 + b.index.minute; b = b[(m >= 570) & (m < 960)]
    D = b.groupby(b.index.normalize()).agg(R9.AGG); regs[tk] = pd.Series(np.asarray(run_state_machine(D)[0]), index=D.index)
R = pd.DataFrame(regs).sort_index(); bs = ((R == -1).sum(axis=1) / R.notna().sum(axis=1)); LAST = bs.index[-1]
def bear_prior(day):
    day = pd.Timestamp(day).normalize()
    if day > LAST + pd.Timedelta(days=3): return np.nan
    k = bs.index.searchsorted(day) - 1; return bs.iat[k] if k >= 0 else np.nan
# ---- live book
T = pd.read_pickle(SP + 't713A.pkl')['T']; C = T[T.entry >= '2019-08-13'].reset_index(drop=True); C['BS'] = [bear_prior(d) for d in C.entry]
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
print('945 BREADTH REGIME IN THE BOOKS. BEARSHARE = share of the 54 names with a bear daily vector at the prior close.\n(1) LIVE large-cap book')
base, nb, wb = book(C); print(fmt('LIVE', base, nb, wb))
C['bb'] = pd.cut(C.BS, [-.01, .3, .5, .7, 1.01], labels=['<30%', '30-50%', '50-70%', '>=70%'])
print('   candidates by breadth bucket (all candidates, not just booked): ' + ' | '.join(f"{k} n {len(g)} win {(g.ret > 0).mean():.1%} mean {g.ret.mean():+.3%}" for k, g in C.groupby('bb')))
D1 = C[~(C.BS < .3)]; r, n, w = book(D1); ok, ne, p = verdict(r, base, bd); print(fmt('L1 skip when BEARSHARE < 30%', r, n, w) + f" | eras {ne}/3 P {p:.0%} -> {'PASS' if ok else 'fail'}")
# ---- daily high-prob book (936 A)
def naive(ix):
    ix = pd.to_datetime(ix); return ix.tz_localize(None) if getattr(ix, 'tz', None) is not None else ix
S = pd.read_pickle(SP + 'e705.pkl').sort_values('t').reset_index(drop=True); S['t'] = naive(S.t); S['exit'] = naive(S.exit)
tt = S.t.values; v = S.W_O300.values; cut = np.full(len(S), np.nan)
for d in np.unique(tt):
    a, b_ = np.searchsorted(tt, d - np.timedelta64(365, 'D')), np.searchsorted(tt, d)
    if b_ - a >= 100: cut[tt == d] = np.quantile(v[a:b_], .8)
S['top'] = (v >= cut) & ~np.isnan(cut)
RAW = pd.read_pickle(SP + 'daily660.pkl')
rj = json.load(open('/home/claude/data924/raw/VIX_1d.json'))['chart']['result'][0]
vx = pd.Series(rj['indicators']['quote'][0]['close'], index=pd.to_datetime(rj['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()).dropna(); vx = vx[~vx.index.duplicated()]
C_ = pd.concat({t: RAW[t].close for t in sorted(set(S.tk)) if t in RAW}, axis=1); C_.index = naive(C_.index); C_ = C_[C_.index >= '2017-06-01'].ffill()
vrel = (vx <= vx.rolling(20).mean()).shift(1).reindex(C_.index).ffill(); S['GATE'] = [bool(vrel.get(t, False)) for t in S.t]; S['BS'] = [bear_prior(t) for t in S.t]
idx = C_.index; st = S.t.min(); eras = {'2018': (idx >= '2018-01-01') & (idx < '2019-01-01'), '19-21': (idx >= '2019-01-01') & (idx < '2022-01-01'), '22-23': (idx >= '2022-01-01') & (idx < '2024-01-01'), '24-26': idx >= '2024-01-01'}
def show(nm, D):
    eq, tk_, _ = hp_book(D.assign(score=D.W_O300), C_, 6, 'score'); f = metrics(eq, idx >= st); er = {k: metrics(eq, m & (idx >= st))['CAGR'] for k, m in eras.items()}
    print(f"  {nm:30s} flips {len(D):5d} trades {len(tk_):4d} win {np.mean(tk_ > 0):.0%} | CAGR {f['CAGR']:+.1%} Sharpe {f['Sharpe']:.2f} maxDD {f['MDD']:.1%} | eras " + ' '.join(f"{k} {v_:+.1%}" for k, v_ in er.items()))
    return f, er
print('\n(2) DAILY high-prob book (W_O300 top fifth, 6 slots)')
bf, ber = show('BASE: top + VIX relief', S[S.top & S.GATE])
for nm, msk in (('H1: top + (VIX relief or BS>=50%)', S.top & (S.GATE | (S.BS >= .5))), ('H2: top + VIX relief + BS>=30%', S.top & S.GATE & ~(S.BS < .3)), ('H3: top + BS>=50%', S.top & (S.BS >= .5))):
    f, er = show(nm, S[msk]); ne = sum(er[k] > ber[k] for k in er); ok = f['Sharpe'] > bf['Sharpe'] and f['MDD'] >= bf['MDD'] and ne >= 3
    print(f"      eras better {ne}/4 -> {'PASS' if ok else 'fail'}")
