"""769: 4h flips as the entry for thesis longs (declared in IDEOLOGY.md before results). Same hindsight conditioning as 768 on the ~2-year 4h window."""
import sys, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore'); sys.path.insert(0, 'xs')
from vector_pine import run_state_machine
SP = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/'
H = pd.read_pickle(SP + 'h730.pkl'); DD = pd.read_pickle(SP + 'scan/d.pkl')
COST = 0.0002

def reg_of(df): return np.asarray(run_state_machine(df[['open', 'high', 'low', 'close']].assign(datetime=df.index))[0])
def to4h(x):
    x = x.copy(); x.index = pd.DatetimeIndex(x.index).tz_convert('America/New_York').tz_localize(None); m = x.index.hour * 60 + x.index.minute; x = x[(m >= 570) & (m < 960)]
    b = np.where(x.index.hour * 60 + x.index.minute < 810, 0, 1)
    B = x.groupby([x.index.normalize(), b]).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'), close=('close', 'last'))
    B.index = [d + pd.Timedelta(hours=13, minutes=30) if k == 0 else d + pd.Timedelta(hours=16) for d, k in B.index]; return B

def walk(c, enter, exit_):
    r = np.r_[0, c[1:] / c[:-1] - 1]; pnl = np.zeros(len(c)); held = False; n = 0; days = []; e = 0
    for i in range(1, len(c)):
        if held:
            pnl[i] += r[i]
            if exit_[i]: pnl[i] -= COST; held = False; days.append(i - e)
        elif enter[i]:
            pnl[i] -= COST; held = True; n += 1; e = i
    if held: days.append(len(c) - 1 - e)
    return pnl, n, (np.mean(days) / 2 if days else np.nan)                       # 2 bars a day -> days

rows = []
for t in sorted(set(H) & set(DD)):
    try:
        B = to4h(H[t])
        if len(B) < 400: continue
        d = DD[t][['open', 'high', 'low', 'close']].copy(); d.index = pd.DatetimeIndex(d.index).normalize(); d = d[~d.index.duplicated()]
        # Dec 16 daily bar from the hourly data if the daily file stops earlier
        last = B.index[-1].normalize()
        if last > d.index[-1]:
            g = B[B.index.normalize() == last]; d.loc[last] = [g.open.iloc[0], g.high.max(), g.low.min(), g.close.iloc[-1]]
        dreg = pd.Series(reg_of(d), index=d.index)
        W = d.resample('W-FRI').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna(); wreg = pd.Series(reg_of(W), index=W.index)
        h4 = reg_of(B)
    except Exception: continue
    T = B.index; day = T.normalize(); close16 = (T.hour == 16)
    # completed daily state: at a 13:30 bar use the prior day's state, at the 16:00 bar today's
    dprev = dreg.shift(1).reindex(day).values; dnow = dreg.reindex(day).values; ds = np.where(close16, dnow, dprev)
    # completed weekly state: Friday's state applies from that Friday's 16:00 bar
    wk = W.index.values; k = np.searchsorted(wk, day.values, side='right') - 1; ws_prior = np.where(k >= 0, wreg.values[np.clip(k, 0, None)], np.nan)
    isfri16 = close16 & np.isin(day.values, wk)
    kk = np.searchsorted(wk, day.values, side='left') - 1; ws_before = np.where(kk >= 0, wreg.values[np.clip(kk, 0, None)], np.nan)
    ws = np.where(isfri16, ws_prior, ws_before)
    start = T[min(120, len(T) - 1)]; m = np.asarray(T >= start); c = B.close.values
    up4 = np.r_[False, (h4[1:] == 1) & (h4[:-1] != 1)] & m; dn4 = h4 == -1
    dup = np.r_[False, (ds[1:] == 1) & (ds[:-1] != 1)] & close16 & m; ddn = (ds == -1) & close16
    wup = np.r_[False, (ws[1:] == 1) & (ws[:-1] != 1)] & isfri16 & m; wdn = (ws == -1) & isfri16
    R = {'H4/H4': walk(c, up4, dn4), 'H4(D)/D': walk(c, up4 & (ds == 1), ddn), 'H4/W': walk(c, up4, wdn), 'H4(W)/W': walk(c, up4 & (ws == 1), wdn),
         'D/D': walk(c, dup, ddn), 'W/W': walk(c, wup, wdn)}
    i0 = int(np.argmax(m)); bh = np.r_[0, c[1:] / c[:-1] - 1]; bh[:i0 + 1] = 0; bh[i0] = -COST; R['BH'] = (bh, 1, np.nan)
    row = dict(tk=t, bh_tot=c[-1] / c[i0] - 1, doubled=bool((c[i0:] >= 2 * c[i0]).any()))
    for key, (pnl, n, hold) in R.items():
        dpl = pd.Series(pnl, index=T)[m]; dpl = dpl.groupby(dpl.index.normalize()).sum(); eq = (1 + dpl).cumprod(); yrs = len(dpl) / 252
        row[key + '_cagr'] = eq.iloc[-1] ** (1 / yrs) - 1; row[key + '_mdd'] = (eq / eq.cummax() - 1).min(); row[key + '_n'] = n; row[key + '_hold'] = hold; row[key + '_log'] = np.log(eq.iloc[-1])
        for y in (2025, 2026):
            x = dpl[dpl.index.year == y]; row[f'{key}_{y}'] = (1 + x).prod() ** (252 / max(len(x), 1)) - 1 if len(x) else np.nan
    row['start'] = start; rows.append(row)
D = pd.DataFrame(rows); q5 = D.bh_tot.quantile([.2, .8])
G = {'RIGHT (top 20%)': D.bh_tot >= q5[.8], 'DOUBLED (2x)': D.doubled, 'WRONG (bottom 20%)': D.bh_tot <= q5[.2], 'BROKEN (<= -30%)': D.bh_tot <= -.30, 'ALL': D.bh_tot == D.bh_tot}
K = ['BH', 'H4/H4', 'H4(D)/D', 'H4/W', 'H4(W)/W', 'D/D', 'W/W']
print(f"769: {len(D)} S&P names; window {D.start.median():%Y-%m-%d} -> Dec 16 2026; RIGHT cut >= {q5[.8]:+.0%}, WRONG cut <= {q5[.2]:+.0%}; doubled {int(D.doubled.sum())}, broken {int((D.bh_tot <= -.3).sum())}")
for g, mk in G.items():
    X = D[mk]; print(f"\n  {g} (n {len(X)}) medians")
    for k in K:
        cap = (X[k + '_log'] / X['BH_log']).median() if g.startswith(('RIGHT', 'DOUBLED')) else np.nan
        print(f"   {k:8s} CAGR {X[k + '_cagr'].median():+.1%}  maxDD {X[k + '_mdd'].median():+.0%}  trades {X[k + '_n'].median():.0f}  hold {X[k + '_hold'].median():.0f}d" + (f"  capture {cap:.0%}" if cap == cap else '')
              + f"  | 2025 {X[k + '_2025'].median():+.1%} / 2026 {X[k + '_2026'].median():+.1%}")
pd.to_pickle(D, SP + 'r769.pkl')
