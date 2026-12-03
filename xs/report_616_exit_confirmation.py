"""Report 616 (Dec 3 2026, Rey: 'June 25 2018 is the perfect example: we close below the vector, get manipulated out, then it drifts to the stop'). DECLARED BEFORE RESULTS.
Fact check first (SPY, unadjusted): Jun 25 2018 gapped down, open 273.44 already below the bull line 274.69, closed 271.00 (-1.4%); the exit filled the next open at 271.64; price made a lower low 269.18 on Jun 27 (-0.9% under the fill), then recovered to 279.8 by Jul 13; the vector re-flipped Jul 17, re-entry Jul 18 open 280.56 (+3.3% above the exit). So the exit was right for two more days and then whipsawed.
Question: is a close below the vector a fake-out often enough that CONFIRMING the exit pays? Variants of the exit, same entries (the report 608 gated daily small-cap flips, 638; entry next open; 1% cost), bull stop line S = the vector level on the bar before the first close below it:
 E1 = current (first close below S, exit next open).
 E2 = need TWO consecutive closes below S, exit next open after the second.
 E3 = need a close at least 0.5 ATR below S, exit next open.
 E4 = need the close below S AND the next close still below the first breach close (lower close; no reclaim), exit next open after it.
Hypothesis (Rey's): the confirmation variants beat E1 (fewer whipsaw exits). Mechanism against: confirmation adds give-back on real breakdowns (the first-day gap-down is where most of the loss is), and the whipsaw rate may be balanced by true breakdown deterioration. Also reported: whipsaw rate = share of E1 exits after which price closes back above S within 10 sessions.
Read: paired per-trade difference vs E1 by era (train 2019-21, test 22-23 and 24-26), cluster by month; bar = positive paired diff in train, 22-23 and 24-26, test t >= 2.8 (3 variants). Also SPY / QQQ long-only vector total CAGR and maxDD under each variant 2018-2026 (report 612b rules).
"""
import sys, pickle, numpy as np, pandas as pd, statsmodels.api as sm, warnings; warnings.filterwarnings('ignore')
WT = '/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/wt_main'; sys.path.insert(0, WT); import daily_small as DS
W = pickle.load(open('/tmp/claude-0/-home-claude/6d3c83e1-1a4a-5a0a-8647-c2590d1d30a4/scratchpad/ext/wide_daily_ohlcv.pkl', 'rb')); COST = .01; CUT = .06653153
def eraof(y): return '2018' if y <= 2018 else '2019-21' if y <= 2021 else '2022-23' if y <= 2023 else '2024-26'
def exits(C, O, lev, atr, reg, i):
    """entry flip bar i (bull). returns dict variant -> exit bar index (exit fill at O[idx+1]) or None; and whipsaw flag"""
    n = len(C); m = i + 1
    while m < n - 1 and reg[m] == 1: m += 1
    if m >= n - 1: return None
    S = lev[m - 1]; out = {'E1': m}                                    # first close below S is bar m (reg turned)
    e2 = m + 1 if (m + 1 < n - 1 and C[m + 1] < S) else None
    if e2 is None:                                                      # not confirmed on the next bar: keep looking while price stays at or below S; if the vector turned bull again, follow it
        k = m + 1
        while k < n - 1 and reg[k] != 1 and C[k] >= S: k += 1
        e2 = None if (k >= n - 1 or reg[k] == 1) else k                  # confirmed later (a close below S again) else None (re-entered the bull)
    out['E2'] = e2
    k = m
    while k < n - 1 and C[k] > S - .5 * atr[m] and reg[k] != 1: k += 1
    out['E3'] = k if (k < n - 1 and C[k] <= S - .5 * atr[m]) else None
    out['E4'] = m + 1 if (m + 1 < n - 1 and C[m + 1] < C[m]) else None
    ws = any(C[x] > S for x in range(m + 1, min(m + 11, n)))          # whipsaw: closes back above S within 10 sessions
    return out, ws
rows = []
for tk, q in W.items():
    q = q[['open', 'high', 'low', 'close', 'volume']].dropna(); q = q[q.volume > 0]
    if len(q) < 300: continue
    reg, lev, atr, _ = DS.run_state_machine(q.assign(datetime=q.index)); reg = np.asarray(reg); lev = np.asarray(lev); atr = np.asarray(atr); n = len(q); O = q.open.values; C = q.close.values; ix = q.index; dv = (q.close * q.volume).rolling(20).median().values; i = 14
    while i < n - 3:
        if reg[i] == 1 and reg[i - 1] != 1:
            j = i + 1
            while j < n - 1 and reg[j] == 1: j += 1
            if j < n - 1 and reg[j] != 1 and C[i] < 5 and dv[i] >= 5e5 and atr[i] / C[i] >= CUT:
                res = exits(C, O, lev, atr, reg, i)
                if res is not None:
                    ex, ws = res; en = O[i + 1]; r = dict(tk=tk, t=ix[i], ws=ws)
                    for v in ('E1', 'E2', 'E3', 'E4'):
                        k = ex[v] if ex[v] is not None else ex['E1']          # not confirmed -> the plain vector exit (conservative)
                        r[v] = O[k + 1] / en - 1; r['f' + v] = ex[v] is not None
                    rows.append(r)
            i = j
        else: i += 1
T = pd.DataFrame(rows); T['era'] = T.t.dt.year.map(eraof); T['m'] = T.t.dt.to_period('M')
print('flips', len(T), '| whipsaw rate of E1 exits (price closes back above the bull line within 10 sessions): %.0f%%' % (T.ws.mean() * 100), '| by era', T.groupby('era').ws.mean().round(2).to_dict())
def ct(x, g): return sm.OLS(x, np.ones(len(x))).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(g)[0]}).tvalues[0] if len(x) > 8 else np.nan
for e in ('ALL', '2019-21', '2022-23', '2024-26'):
    g = T if e == 'ALL' else T[T.era == e]; print(f'\n== {e} n {len(g)}: E1 net {(g.E1-COST).mean()*100:+.2f}% med {(g.E1-COST).median()*100:+.2f}%')
    for v in ('E2', 'E3', 'E4'): d = g[v] - g.E1; print(f'   {v}: net {(g[v]-COST).mean()*100:+7.2f}% med {(g[v]-COST).median()*100:+6.2f}% win {((g[v]-COST)>0).mean()*100:3.0f}%  paired diff {d.mean()*100:+6.2f}pp t {ct(d.values, g.m):+4.1f}  confirmed on {g["f"+v].mean()*100:.0f}% of trades')
# SPY / QQQ
import yfinance as yf
def idx(tk, hist):
    d = yf.download(tk, start=hist, progress=False, auto_adjust=True); d.columns = [c[0].lower() if isinstance(c, tuple) else c.lower() for c in d.columns]; d.index = pd.to_datetime(d.index).tz_localize(None); d = d[['open', 'high', 'low', 'close', 'volume']].dropna()
    reg, lev, atr, _ = DS.run_state_machine(d.assign(datetime=d.index)); reg = np.asarray(reg); lev = np.asarray(lev); atr = np.asarray(atr); C = d.close.values; O = d.open.values; n = len(d); ix = d.index; res = {v: np.zeros(n) for v in ('E1', 'E2', 'E3', 'E4')}; pos = {v: np.zeros(n) for v in res}; chg = {v: np.zeros(n) for v in res}
    i = 1
    while i < n - 3:
        if reg[i] == 1 and reg[i - 1] != 1:
            ex = exits(C, O, lev, atr, reg, i)
            if ex is None: break
            ex = ex[0]
            for v in res:
                k = ex[v] if ex[v] is not None else ex['E1']; pos[v][i + 1:k + 1] = 1; chg[v][i + 1] += 1; chg[v][min(k + 1, n - 1)] += 1
            j = i + 1
            while j < n - 1 and reg[j] == 1: j += 1
            i = j
        else: i += 1
    bh = pd.Series(O, index=ix).shift(-1) / pd.Series(O, index=ix) - 1; out = {}
    for v in res: sr = pd.Series(pos[v], index=ix) * bh - pd.Series(chg[v], index=ix) * .0002; s = sr[ix >= '2018-01-02'].dropna(); e = (1 + s).cumprod(); out[v] = ((e.iloc[-1] ** (252 / len(s)) - 1) * 100, (e / e.cummax() - 1).min() * 100)
    s = bh[ix >= '2018-01-02'].dropna(); e = (1 + s).cumprod(); out['BH'] = ((e.iloc[-1] ** (252 / len(s)) - 1) * 100, (e / e.cummax() - 1).min() * 100); return out
for tk, h in (('SPY', '1993-02-01'), ('QQQ', '1999-03-10')):
    o = idx(tk, h); print(f'\n{tk} long-only 2018-2026 CAGR / maxDD: ' + '  '.join(f'{k} {v[0]:+.2f}% / {v[1]:.1f}%' for k, v in o.items()))
