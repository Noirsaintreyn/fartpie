"""767: each leg on its own vector (long leg held while bull, short leg held short while bear), 1d / 4h / 1h. Declared in IDEOLOGY.md before results."""
import sys, json, time, numpy as np, pandas as pd, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
PAIRS = [('HWM', 'JBHT', None), ('JBL', 'FLEX', None), ('AMT', 'MET', 1.0), ('NRG', 'XLU', 1.0), ('MU', 'SOXX', None)]
TK = sorted({t for p in PAIRS for t in p[:2]} | {'SPY'})
COST, BORROW = 0.0002, 0.01
d766 = pd.read_pickle(SP + 'r766.pkl'); BETA = d766['BETA']; OUT766 = d766['OUT']

def reg_of(df):
    return pd.Series(np.asarray(run_state_machine(df[['open', 'high', 'low', 'close']].assign(datetime=df.index))[0]), index=df.index)

# ---------------- bars
X = yf.download(TK, start='2016-06-01', end='2026-12-17', interval='1d', group_by='ticker', progress=False, auto_adjust=True)
DAY = {t: X[t][['Open', 'High', 'Low', 'Close']].dropna().rename(columns=str.lower) for t in TK}
for t in DAY: DAY[t].index = pd.DatetimeIndex(DAY[t].index).tz_localize(None).normalize()
H1 = {}
for t in TK:
    for k in range(3):
        try:
            h = yf.download(t, period='730d', interval='1h', progress=False, auto_adjust=True, prepost=False)
            if len(h): break
        except Exception: time.sleep(5)
    h.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in h.columns]
    h.index = pd.DatetimeIndex(h.index).tz_convert('America/New_York').tz_localize(None); m = h.index.hour * 60 + h.index.minute
    H1[t] = h[(m >= 570) & (m < 960)][['open', 'high', 'low', 'close']].dropna(); time.sleep(.5)
def to4h(x):
    b = np.where(x.index.hour * 60 + x.index.minute < 810, 0, 1)
    B = x.groupby([x.index.normalize(), b]).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'))
    B.index = [d + pd.Timedelta(hours=13, minutes=30) if k == 0 else d + pd.Timedelta(hours=16) for d, k in B.index]; return B
H4 = {t: to4h(H1[t]) for t in TK}
TF = {'1d': (DAY, 1), '4h': (H4, 2), '1h': (H1, 7)}

def leg_pnl(bars, side, hser, bpd):
    """bar P&L of one leg run on its own vector; side +1 long-while-bull, -1 short-while-bear. size fixed at entry (h for shorts)."""
    reg = reg_of(bars); c = bars.close; r = c.pct_change().fillna(0).values; on = (reg.values == (1 if side > 0 else -1))
    pnl = np.zeros(len(c)); size = 0.; n = 0; held = False
    for i in range(1, len(c)):
        if held: pnl[i] += side * size * r[i] - (size * BORROW / 252 / bpd if side < 0 else 0)
        if on[i] and not held:
            hd = c.index[i].normalize(); size = 1. if side > 0 else float(hser.asof(hd)) if hser is not None else 1.
            if not np.isfinite(size): continue
            held = True; n += 1; pnl[i] -= COST * size
        elif held and not on[i]:
            held = False; pnl[i] -= COST * size
    return pd.Series(pnl, index=c.index), n

def daily(s): return s.groupby(s.index.normalize()).sum()
def stats(d):
    if not len(d) or d.std() == 0: return dict(cagr=None, sharpe=None, mdd=None)
    eq = (1 + d).cumprod(); yrs = len(d) / 252
    return dict(cagr=float(eq.iloc[-1] ** (1 / yrs) - 1), sharpe=float(d.mean() / d.std() * np.sqrt(252)), mdd=float((eq / eq.cummax() - 1).min()))
def f(x, p=True): return '   -  ' if x is None else (f"{x:+.1%}" if p else f"{x:.2f}")

RES = {}; START = {'1d': pd.Timestamp('2018-01-01')}
t0 = max(H1[t].index[0] for t in TK).normalize() + pd.Timedelta(days=40)                     # let the intraday vector warm up
for tf in ('4h', '1h'): START[tf] = t0
print(f"767: intraday window {t0:%Y-%m-%d} -> {H1['SPY'].index[-1]:%Y-%m-%d} (Yahoo 1h, regular hours); daily from 2018-01")
for tf, (BARS, bpd) in TF.items():
    print(f"\n===== {tf}")
    for L, S, fixed in PAIRS:
        h = (BETA[L] / BETA[S]).clip(.25, 3) if fixed is None else pd.Series(fixed, index=BETA.index)
        pl, nl = leg_pnl(BARS[L], 1, None, bpd); ps, ns = leg_pnl(BARS[S], -1, h, bpd)
        dl, ds = daily(pl), daily(ps); j = dl.index.union(ds.index); dl, ds = dl.reindex(j).fillna(0), ds.reindex(j).fillna(0)
        dl, ds = dl[dl.index >= START[tf]], ds[ds.index >= START[tf]]; tot = dl + ds
        p1 = OUT766[f'{L}/{S}']['res']['P1']['daily']; p1 = p1[(p1.index >= tot.index[0]) & (p1.index <= tot.index[-1])]
        a, al, as_ = stats(tot), stats(dl), stats(ds)
        if tf == '1d': per = [(e, (tot.index.year >= x) & (tot.index.year <= y)) for e, x, y in (('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026))]
        else: per = [(str(y), tot.index.year == y) for y in (2025, 2026)]
        RES[(tf, L)] = dict(tot=tot, dl=dl, ds=ds, nl=nl, ns=ns, p1=p1)
        print(f"  {L}/{S}: LEGS CAGR {f(a['cagr'])} Sharpe {f(a['sharpe'], False)} maxDD {f(a['mdd'])} | long leg alone {f(al['cagr'])} ({f(al['sharpe'], False)}) | short-leg contribution {f(float(ds.sum()))} total, "
              f"{f(as_['cagr'])} a year | spread P1 same window {f(stats(p1)['cagr'])} ({f(stats(p1)['sharpe'], False)}) | entries long {nl} short {ns}")
        print('     by period LEGS / long alone / short contrib: ' + ' | '.join(f"{e} {f(stats(tot[m])['cagr'])} / {f(stats(dl[m])['cagr'])} / {f(float(ds[m].sum()))}" for e, m in per))
    bk = pd.concat([RES[(tf, L)]['tot'] for L, _, _ in PAIRS], axis=1).fillna(0).mean(axis=1); bl = pd.concat([RES[(tf, L)]['dl'] for L, _, _ in PAIRS], axis=1).fillna(0).mean(axis=1)
    spy = DAY['SPY'].close.pct_change(); spy = spy[(spy.index >= bk.index[0]) & (spy.index <= bk.index[-1])].fillna(0)
    b, b2, s_ = stats(bk), stats(bl), stats(spy)
    print(f"  BOOK of five, LEGS: CAGR {f(b['cagr'])} Sharpe {f(b['sharpe'], False)} maxDD {f(b['mdd'])} corr SPY {bk.corr(spy.reindex(bk.index).fillna(0)):.2f} | long legs only {f(b2['cagr'])} ({f(b2['sharpe'], False)}, DD {f(b2['mdd'])}) | SPY {f(s_['cagr'])} ({f(s_['sharpe'], False)})")
    RES[(tf, 'BOOK')] = dict(book=bk, longs=bl, spy=spy)
pd.to_pickle(RES, SP + 'r767.pkl')
