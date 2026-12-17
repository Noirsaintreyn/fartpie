"""766: descriptive backtest of the five research positions' vector rules (declared in IDEOLOGY.md before results).
P1 spread vector, P2 confirmed (spread bull + long leg bull + short leg bear), L long leg alone. Fills at the signal close, vector exits only,
2bp per side per leg, 1%/yr borrow on the short notional, hedge = beta(long)/beta(short) at entry (252d vs SPY, clipped .25-3; AMT/MET 1.0)."""
import sys, json, time, numpy as np, pandas as pd, warnings, yfinance as yf
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
PAIRS = [('HWM', 'JBHT', None), ('JBL', 'FLEX', None), ('AMT', 'MET', 1.0), ('NRG', 'XLU', 1.0), ('MU', 'SOXX', None)]
TK = sorted({t for p in PAIRS for t in p[:2]} | {'SPY'})
COST, BORROW = 0.0002, 0.01
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]

X = yf.download(TK, start='2016-06-01', end='2026-12-17', interval='1d', group_by='ticker', progress=False, auto_adjust=True)
B = {t: X[t][['Open', 'High', 'Low', 'Close']].dropna().rename(columns=str.lower) for t in TK}
for t in B: B[t].index = pd.DatetimeIndex(B[t].index).tz_localize(None).normalize()
idx = B['SPY'].index
C = pd.DataFrame({t: B[t].close for t in TK}).reindex(idx).ffill(); R = C.pct_change()
BETA = pd.DataFrame({t: R[t].rolling(252).cov(R.SPY) / R.SPY.rolling(252).var() for t in TK})

def vreg(df):
    reg, lv, atr, fl = run_state_machine(df[['open', 'high', 'low', 'close']].assign(datetime=df.index)); return pd.Series(np.asarray(reg), index=df.index), pd.Series(np.asarray(lv, float), index=df.index)

REG = {t: vreg(B[t])[0].reindex(idx).ffill() for t in TK}

def spread_series(L, S, fixed):
    h = (BETA[L] / BETA[S]).clip(.25, 3) if fixed is None else pd.Series(fixed, index=idx)
    r = (R[L] - h.shift(1) * R[S]).fillna(0); s = 100 * (1 + r).cumprod()
    o = s.shift(1).fillna(s); df = pd.DataFrame(dict(open=o, high=np.maximum(o, s), low=np.minimum(o, s), close=s))
    reg, lv = vreg(df); return s, reg, lv, h

def run(L, S, h_ser, entry, exitc, short=True):
    """walk days: entry(i) / exitc(i) booleans; P&L per $1 long notional with h fixed at entry"""
    pos = False; h = 0.; e0 = None; daily = pd.Series(0., index=idx); trades = []; cum = 1.
    for i in range(1, len(idx)):
        d = idx[i]
        if pos:
            r = R[L].iat[i] - (h * R[S].iat[i] if short else 0) - (h * BORROW / 252 if short else 0)
            daily.iat[i] = r; cum *= 1 + r
            if exitc(i):
                c = COST * (1 + (h if short else 0)); daily.iat[i] -= c; cum *= 1 - c
                trades.append(dict(entry=idx[e0], exit=d, ret=cum - 1, h=h, days=i - e0)); pos = False
        elif entry(i) and i < len(idx) - 1:
            h = float(h_ser.iat[i]) if short else 0.
            if not np.isfinite(h): continue                                    # no 252-day beta yet
            c = COST * (1 + (h if short else 0)); daily.iat[i] -= c; pos = True; e0 = i; cum = 1 - c
    if pos: trades.append(dict(entry=idx[e0], exit=None, ret=cum - 1, h=h, days=len(idx) - 1 - e0))
    return daily, pd.DataFrame(trades)

def stats(daily, T, a=None, b=None):
    d = daily[(daily.index.year >= (a or 0)) & (daily.index.year <= (b or 9999))]
    t = T[(T.entry.dt.year >= (a or 0)) & (T.entry.dt.year <= (b or 9999))] if len(T) else T
    eq = (1 + d).cumprod(); yrs = max(len(d) / 252, 1e-9); dd = (eq / eq.cummax() - 1).min()
    return dict(n=len(t), win=float((t.ret > 0).mean()) if len(t) else None, mean=float(t.ret.mean()) if len(t) else None, med=float(t.ret.median()) if len(t) else None,
                cagr=float(eq.iloc[-1] ** (1 / yrs) - 1) if len(d) else None, sharpe=float(d.mean() / d.std() * np.sqrt(252)) if d.std() > 0 else None, mdd=float(dd), inmkt=float((d != 0).mean()))

START = pd.Timestamp('2018-01-01'); OUT = {}; BOOK = {}
for L, S, fixed in PAIRS:
    PAIR_FIXED = fixed
    s, sreg, slv, h = spread_series(L, S, fixed)
    rl, rs = REG[L], REG[S]; ok = idx >= START
    p1_in = lambda i: ok[i] and sreg.iat[i] == 1 and sreg.iat[i - 1] != 1
    out_ = lambda i: sreg.iat[i] == -1
    conf = (sreg == 1) & (rl == 1) & (rs == -1)
    p2_in = lambda i: ok[i] and bool(conf.iat[i])
    l_in = lambda i: ok[i] and rl.iat[i] == 1 and rl.iat[i - 1] != 1
    l_out = lambda i: rl.iat[i] == -1
    res = {}
    for nm, en, ex, sh in (('P1', p1_in, out_, True), ('P2', p2_in, out_, True), ('L', l_in, l_out, False)):
        daily, T = run(L, S, h, en, ex, sh); daily = daily[daily.index >= START]
        res[nm] = dict(daily=daily, T=T, all=stats(daily, T), eras={e: stats(daily, T, a, b) for e, a, b in ERAS},
                       train=stats(daily, T, 2019, 2021), test_trades=T[(T.entry.dt.year == 2018) | (T.entry.dt.year >= 2022)] if len(T) else T)
    OUT[f'{L}/{S}'] = dict(res=res, s=s, sreg=sreg, slv=slv, h=h)

def fmt(x, p=True): return '   -  ' if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:+.1%}" if p else f"{x:.2f}")
print(f"766: daily {idx[0]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d}; tested from 2018-01; 2bp/side/leg, 1%/yr borrow\n")
for k, v in OUT.items():
    print(f"=== {k} (hedge now {v['h'].iloc[-1]:.2f}; spread vector {'BULL' if v['sreg'].iloc[-1] == 1 else 'BEAR'})")
    for nm in ('P1', 'P2', 'L'):
        r = v['res'][nm]; a = r['all']; T = r['T']
        tt = r['test_trades']; tr = r['train']
        print(f"  {nm:2s} n {a['n']:3d} win {fmt(a['win'])} mean {fmt(a['mean'])} med {fmt(a['med'])} | CAGR {fmt(a['cagr'])} Sharpe {fmt(a['sharpe'], False)} maxDD {fmt(a['mdd'])} in-mkt {a['inmkt']:.0%}"
              f" | train19-21 mean {fmt(tr['mean'])} (n {tr['n']}) test mean {fmt(float(tt.ret.mean()) if len(tt) else None)} (n {len(tt)})")
        print('      eras CAGR ' + ' / '.join(f"{e} {fmt(r['eras'][e]['cagr'])}" for e, _, _ in ERAS) + ' | mean trade ' + ' / '.join(fmt(r['eras'][e]['mean']) for e, _, _ in ERAS))
    print()
# equal-weight book of the five sleeves (NRG as long-only L, the card's expression); P1 and P2 variants
for var in ('P1', 'P2'):
    sl = []
    for k, v in OUT.items():
        nm = 'L' if k.startswith('NRG') else var; sl.append(v['res'][nm]['daily'])
    bk = pd.concat(sl, axis=1).fillna(0).mean(axis=1); BOOK[var] = bk; eq = (1 + bk).cumprod()
    st = stats(bk, pd.DataFrame(columns=['entry', 'ret']).astype({'entry': 'datetime64[ns]'}))
    print(f"BOOK {var} (5 sleeves, 20% each, NRG long-only): CAGR {fmt(st['cagr'])} Sharpe {fmt(st['sharpe'], False)} maxDD {fmt(st['mdd'])} | eras CAGR "
          + ' / '.join(f"{e} {fmt(stats(bk, pd.DataFrame(columns=['entry','ret']).astype({'entry': 'datetime64[ns]'}), a, b)['cagr'])}" for e, a, b in ERAS))
spy = R.SPY[R.index >= START].fillna(0); st = stats(spy, pd.DataFrame(columns=['entry', 'ret']).astype({'entry': 'datetime64[ns]'}))
print(f"SPY buy-and-hold: CAGR {fmt(st['cagr'])} Sharpe {fmt(st['sharpe'], False)} maxDD {fmt(st['mdd'])}; book P1 correlation to SPY {BOOK['P1'].corr(spy):.2f}")
pd.to_pickle(dict(OUT=OUT, BOOK=BOOK, idx=idx, C=C, REG=REG, BETA=BETA), SP + 'r766.pkl')
