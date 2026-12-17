"""768: if the long-term thesis is right, which vector rule captures the move? (declared in IDEOLOGY.md before results)
BH / R1 D-D / R2 W-W / R3 D-in W-out / R4 D-in while W bull, W-out. Groups by 2018->2026 buy-and-hold: RIGHT top quintile, TRIPLED (>=3x its first 2018 close), WRONG bottom quintile."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from report_689_reversal_regime import SP
from vector_pine import run_state_machine
RAW = pd.read_pickle(SP + 'daily660.pkl')
SPX = set(t.replace('.', '-') for t in json.load(open('sp500_tickers.json')))
COST = 0.0002; S0, S1 = pd.Timestamp('2018-01-02'), pd.Timestamp('2026-12-08')
ERAS = [('2018', 2018, 2018), ('19-21', 2019, 2021), ('22-23', 2022, 2023), ('24-26', 2024, 2026)]

def reg_of(df):
    return np.asarray(run_state_machine(df[['open', 'high', 'low', 'close']].assign(datetime=df.index))[0])

def walk(c, enter, exit_):
    """daily P&L for a long-only rule given entry/exit boolean arrays (signal at close i)"""
    r = np.r_[0, c[1:] / c[:-1] - 1]; pnl = np.zeros(len(c)); held = False; n = 0; days = []; e = 0
    for i in range(1, len(c)):
        if held:
            pnl[i] += r[i]
            if exit_[i]: pnl[i] -= COST; held = False; days.append(i - e)
        elif enter[i]:
            pnl[i] -= COST; held = True; n += 1; e = i
    if held: days.append(len(c) - 1 - e)
    return pnl, n, (np.mean(days) if days else np.nan)

rows = []
for t in sorted(SPX & set(RAW)):
    q = RAW[t]; q = q[~q.index.duplicated()].sort_index()
    if q.index[0] > pd.Timestamp('2017-01-31') or q.close.isna().mean() > .01: continue
    q = q[q.index <= S1].dropna(subset=['close'])
    try:
        dreg = reg_of(q)
        W = q.resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()
        wreg = pd.Series(reg_of(W), index=W.index)
    except Exception: continue
    ws = wreg.reindex(q.index, method='ffill').values                                   # state of the last completed week (a Friday's own state applies from its close)
    wfri = q.index.isin(W.index)
    m = np.asarray(q.index >= S0); c = q.close.values
    dflip_up = np.r_[False, (dreg[1:] == 1) & (dreg[:-1] != 1)] & m
    dflip_dn = dreg == -1
    wflip_up = np.r_[False, (ws[1:] == 1) & (ws[:-1] != 1)] & wfri & m
    wdn = (ws == -1) & wfri
    R = {}
    R['R1'] = walk(c, dflip_up, dflip_dn)
    R['R2'] = walk(c, wflip_up, wdn)
    R['R3'] = walk(c, dflip_up, wdn)
    R['R4'] = walk(c, dflip_up & (ws == 1), wdn)
    i0 = np.argmax(m); bh = np.r_[0, c[1:] / c[:-1] - 1]; bh[:i0 + 1] = 0; bh[i0] = -COST
    R['BH'] = (bh, 1, np.nan)
    idx = q.index; row = dict(tk=t, bh_tot=c[-1] / c[i0] - 1, tripled=bool((c[i0:] >= 3 * c[i0]).any()))
    for k, (pnl, n, hold) in R.items():
        d = pd.Series(pnl, index=idx)[m]; eq = (1 + d).cumprod(); yrs = len(d) / 252
        row[k + '_cagr'] = eq.iloc[-1] ** (1 / yrs) - 1; row[k + '_mdd'] = (eq / eq.cummax() - 1).min(); row[k + '_n'] = n; row[k + '_hold'] = hold
        row[k + '_logret'] = np.log(eq.iloc[-1]); row[k + '_inmkt'] = (d != 0).mean()
        for e, a, b in ERAS:
            x = d[(d.index.year >= a) & (d.index.year <= b)]; row[f'{k}_{e}'] = (1 + x).prod() ** (252 / max(len(x), 1)) - 1
    rows.append(row)
D = pd.DataFrame(rows); q5 = D.bh_tot.quantile([.2, .8])
G = {'RIGHT (top 20% buy-and-hold)': D.bh_tot >= q5[.8], 'TRIPLED (3x from Jan 2018)': D.tripled, 'WRONG (bottom 20%)': D.bh_tot <= q5[.2], 'ALL': D.bh_tot == D.bh_tot}
K = ['BH', 'R1', 'R2', 'R3', 'R4']; NAME = dict(BH='buy & hold', R1='D in / D out', R2='W in / W out', R3='D in / W out', R4='D in (W bull) / W out')
print(f"768: {len(D)} S&P names with bars from Jan 2017; window {S0:%Y-%m-%d} -> {S1:%Y-%m-%d}; tripled {int(D.tripled.sum())}; RIGHT cut BH >= {q5[.8]:+.0%}, WRONG cut <= {q5[.2]:+.0%}")
for g, mk in G.items():
    X = D[mk]; print(f"\n  {g} (n {len(X)}) - medians across names")
    for k in K:
        cap = (X[k + '_logret'] / X['BH_logret']).median() if g.startswith(('RIGHT', 'TRIPLED')) else np.nan
        print(f"   {NAME[k]:22s} CAGR {X[k + '_cagr'].median():+.1%}  maxDD {X[k + '_mdd'].median():+.0%}  trades {X[k + '_n'].median():.0f}  avg hold {X[k + '_hold'].median():.0f}d  in-mkt {X[k + '_inmkt'].median():.0%}"
              + (f"  capture {cap:.0%}" if cap == cap else '') + '  | eras ' + ' / '.join(f"{e} {X[f'{k}_{e}'].median():+.1%}" for e, _, _ in ERAS))
pd.to_pickle(D, '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/r768.pkl')
